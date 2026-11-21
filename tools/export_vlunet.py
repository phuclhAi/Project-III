"""Convert the complete author VLU-Net 5-task image pipeline, including CLIP.

The author Lightning checkpoint includes both the restoration network and full
trained OpenCLIP/adapters. No external CLIP download or guessed vector is used.
"""
import argparse
import gc
import importlib.util
import importlib.metadata
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import Resize, InterpolationMode, Normalize
from export_mirage import ROOT, sha256


def module_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def load_vlunet():
    import open_clip
    architecture=module_file('official_vlunet',ROOT/'third_party/VLU-Net/net/Final.py')
    adapters=module_file('official_vlunet_clip',ROOT/'third_party/VLU-Net/net/clip.py')
    clip=open_clip.create_model('ViT-B-32',pretrained=None,device='cpu')
    # The author's LAION ViT-B-32 path uses GELU, not OpenAI QuickGELU.
    if clip.visual.transformer.resblocks[0].mlp.gelu.__class__.__name__!='GELU':
        raise RuntimeError('Unexpected CLIP activation; review author configuration')
    model=nn.Module()
    model.net=architecture.VLUNet(7)
    model.model_degradation=adapters.DA_adapter(clip)
    path=ROOT/'models/VLU-Net/pretrained_ckpt/5task_vlunet.ckpt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    state=checkpoint['state_dict']
    prefix='model_degradation.ad_imageEncoder.clip_model.'
    for key,value in state.items():
        if key.startswith(prefix):
            other=key.replace('.ad_imageEncoder.','.ad_textEncoder.',1)
            if not torch.equal(value,state[other]): raise RuntimeError('Shared CLIP checkpoint copies disagree')
    model.load_state_dict(state,strict=True)
    model.eval()
    del checkpoint,state
    gc.collect()
    return model,path


MEAN=(0.48145466,0.4578275,0.40821073)
STD=(0.26862954,0.26130258,0.27577711)

class TensorNormalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.tensor(MEAN).view(1,3,1,1))
        self.register_buffer('std',torch.tensor(STD).view(1,3,1,1))
    def forward(self,x):
        return (x-self.mean)/self.std

class FixedBicubic(nn.Module):
    """Exact fixed-size separable bicubic AA coefficients from PyTorch itself.

    LiteRT Torch 0.9 has no _upsample_bicubic2d_aa lowering. Resizing is linear;
    resizing a basis recovers its coefficients without approximating the kernel.
    Both the resized tensor and full restoration are checked against torchvision.
    """
    def __init__(self,size):
        super().__init__()
        basis=torch.eye(size).view(1,size,1,size)
        weights=F.interpolate(basis,size=(1,224),mode='bicubic',align_corners=False,antialias=True)[0,:,0,:]
        self.register_buffer('weights',weights.contiguous())
    def forward(self,x):
        x=torch.matmul(x,self.weights)
        return torch.matmul(x.transpose(-1,-2),self.weights).transpose(-1,-2)


class AndroidVLUNet(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
        self.resize=Resize(224,interpolation=InterpolationMode.BICUBIC,antialias=True)
        self.normalize=TensorNormalize()

    def forward(self,rgb):
        image=rgb.permute(0,3,1,2).contiguous()
        # The app uses a square patch, so Resize(224) already equals CenterCrop(224).
        clip_image=self.normalize(self.resize(image))
        features=self.model.model_degradation.get_image_features(clip_image)
        restored=self.model.net(image,features)
        return restored.permute(0,2,3,1).contiguous()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--size',type=int,default=128)
    parser.add_argument('--bundle-android',action='store_true')
    args=parser.parse_args()
    if args.size<16 or args.size%16: parser.error('Size must be divisible by 16')
    stem=f'vlunet_5d_{args.size}_fp32'
    output=ROOT/'artifacts';output.mkdir(exist_ok=True)
    report={'model':'VLU-Net-5D','status':'started','parity_tests':[],
            'mode':'Complete image-dependent OpenCLIP ViT-B-32 + learned image adapter + VLUNet(7)',
            'preprocessing':'RGB float32 NHWC [0,1]; square patch; CLIP bicubic antialias resize to 224 and official mean/std inside model'}
    try:
        torch.set_num_threads(4)
        model,checkpoint=load_vlunet()
        wrapper=AndroidVLUNet(model).eval()
        report.update(checkpoint_sha256=sha256(checkpoint),
                      parameters=sum(p.numel() for p in model.parameters()),
                      restoration_parameters=sum(p.numel() for p in model.net.parameters()),
                      open_clip_version=importlib.metadata.version('open_clip_torch'))
        report['source_files_sha256']={name:sha256(ROOT/name) for name in (
            'third_party/VLU-Net/net/Final.py','third_party/VLU-Net/net/clip.py',
            'third_party/VLU-Net/test.py','third_party/VLU-Net/utils/dataset_utils_clip.py')}
        report['clip_configuration']={'architecture':'ViT-B-32','author_pretrained_tag':'laion2b_s34b_b79k','activation':'GELU','full_weights_from_author_five_task_checkpoint':True}
        print('Full 5D checkpoint strict load OK',report['parameters'],flush=True)
        index=np.arange(args.size**2).reshape(1,args.size,args.size,1)
        golden=((index*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
        samples=[golden,np.random.default_rng(2026).random(golden.shape,dtype=np.float32),np.zeros_like(golden)]
        references=[]
        preprocessing_errors=[]
        with torch.no_grad():
            for i,x in enumerate(samples):
                image=torch.from_numpy(x).permute(0,3,1,2).contiguous()
                resized=wrapper.resize(image)
                preprocess_error=float((wrapper.normalize(resized)-Normalize(MEAN,STD)(resized)).abs().max())
                preprocessing_errors.append(preprocess_error)
                if preprocess_error>1e-7: raise RuntimeError('CLIP normalization changed')
                y=wrapper(torch.from_numpy(x)).numpy()
                if not np.isfinite(y).all(): raise RuntimeError('Non-finite PyTorch output')
                references.append(y)
                print('PyTorch full pipeline sample',i,flush=True)
        report['normalization_rewrite_reference_max_abs_errors']=preprocessing_errors
        original_resize=wrapper.resize
        wrapper.resize=FixedBicubic(args.size)
        resize_errors=[];pipeline_errors=[]
        with torch.no_grad():
            for i,x in enumerate(samples):
                image=torch.from_numpy(x).permute(0,3,1,2).contiguous()
                resize_error=float((wrapper.resize(image)-original_resize(image)).abs().max())
                resize_errors.append(resize_error)
                if resize_error>2e-6: raise RuntimeError('Fixed bicubic differs from torchvision')
                delta=np.abs(wrapper(torch.from_numpy(x)).numpy()-references[i])
                row={'sample':i,'mae':float(delta.mean()),'max_abs_error':float(delta.max())}
                pipeline_errors.append(row);print('Bicubic rewrite vs original pipeline',row,flush=True)
                if delta.max()>.0001: raise RuntimeError('Bicubic rewrite changed restoration output')
        report['bicubic_rewrite']={'method':'Separable fixed-size matrix coefficients obtained from official PyTorch bicubic antialias resize of basis vectors','preprocessing_max_abs_errors':resize_errors,'full_pipeline_tests':pipeline_errors}
        import litert_torch
        from ai_edge_litert.interpreter import Interpreter
        print('Converting complete VLU-Net pipeline…',flush=True)
        start=time.perf_counter()
        edge=litert_torch.convert(wrapper,(torch.from_numpy(golden),))
        path=output/(stem+'.tflite')
        edge.export(str(path))
        report['conversion_seconds']=time.perf_counter()-start
        runtime=Interpreter(model_path=str(path),num_threads=4)
        runtime.allocate_tensors()
        inp=runtime.get_input_details()[0];out=runtime.get_output_details()[0]
        for i,(x,ref) in enumerate(zip(samples,references)):
            runtime.set_tensor(inp['index'],x);runtime.invoke()
            actual=runtime.get_tensor(out['index'])
            delta=np.abs(actual-ref)
            row={'sample':i,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),
                 'passed':bool(np.isfinite(actual).all() and delta.mean()<=.0005 and delta.max()<=.002)}
            report['parity_tests'].append(row);print('Parity',row,flush=True)
        if not all(r['passed'] for r in report['parity_tests']): raise RuntimeError('VLU-Net parity failed')
        golden_path=output/(stem+'.tflite.output.f32')
        references[0].astype('<f4').tofile(golden_path)
        report.update(status='converted_and_parity_passed',bytes=path.stat().st_size,tflite_sha256=sha256(path))
        from package_model import package_rgb
        bundle=package_rgb(path,report)
        report['android_bundle']=bundle.name
        if args.bundle_android:
            import shutil
            assets=ROOT/'android/app/src/main/assets/models'
            for p in (path,golden_path): shutil.copy2(p,assets/p.name)
        print('PASS',path,flush=True)
    except Exception as e:
        report.update(status='failed',error_type=type(e).__name__,error=str(e)[:5000]);raise
    finally:
        (output/(stem+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()

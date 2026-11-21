"""Export official DFPIR 5D with the seven authors' CLIP text prompts.

CLIP text embeddings are computed offline for the exact evaluation prompts.
The restoration network keeps a second float32 [1,512] input, so no routing is
frozen to one prompt. Arbitrary free-text prompting is outside this mobile mode.
"""
from pathlib import Path
import argparse
import ast
import gc
import json
import shutil
import sys
import time
import types
import zipfile

import numpy as np
import torch
from export_mirage import ROOT, sha256

LABELS = ['Khử nhiễu σ15','Khử nhiễu σ25','Khử nhiễu σ50','Khử mưa','Khử sương mù','Khử nhòe chuyển động','Tăng sáng']

def load_dfpir():
    source = ROOT/'third_party/DFPIR/net/model.py'
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    clean = []
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module in ('net.arch_util','net.local_arch','huggingface_hub'):
            continue  # Imported names are not used by the shipped architecture.
        if isinstance(node,ast.Import):
            node.names = [a for a in node.names if a.name not in ('clip','torchvision','torchvision.transforms')]
            if not node.names: continue
        clean.append(node)
    tree.body=clean
    module=types.ModuleType('official_dfpir')
    module.__file__=str(source)
    sys.modules[module.__name__]=module
    exec(compile(tree,str(source),'exec'),module.__dict__)
    checkpoint=next((ROOT/'models/DFPIR').glob('DFPIR-5D-*.pth.tar'))
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']
    model=module.ChannelShuffle_skip_textguaid(device='cpu').eval()
    # The official checkpoint retains three legacy attention scalars per block.
    # The released test script filters these out, and its forward uses attn4
    # only. Retain the trained scalars as unused parameters so that ALL weights
    # still load strictly; the released forward is left byte-for-byte intact.
    extra=set(weights)-set(model.state_dict())
    allowed={f'{p}.select_attn.attn{i}' for p in ['encoder_shuffle_channel1','encoder_shuffle_channel2','encoder_shuffle_channel3','latent_shuffle_channel'] for i in (1,2,3)}
    if not extra.issubset(allowed): raise RuntimeError(f'Unexpected checkpoint parameters: {sorted(extra-allowed)}')
    for name in sorted(extra):
        parent,parameter=name.rsplit('.',1)
        if list(weights[name].shape)!=[1]: raise RuntimeError(f'Unexpected legacy scalar shape: {name}')
        model.get_submodule(parent).register_parameter(parameter,torch.nn.Parameter(torch.empty_like(weights[name])))
    model.load_state_dict(weights,strict=True)
    return model,source,checkpoint,sorted(extra)

def official_prompts():
    source=ROOT/'third_party/DFPIR/test_5D_DFPIR.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    prompts=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='inputext' for t in node.targets))
    assert len(prompts)==7
    return prompts,source

def make_embeddings(prompts):
    sys.path.insert(0,str(ROOT/'third_party/CLIP'))
    import clip
    checkpoint=ROOT/'models/CLIP/ViT-B-32.pt'
    lock=json.loads((ROOT/'research/upstream/clip-source-lock.json').read_text())
    if sha256(checkpoint)!=lock['sha256']: raise RuntimeError('CLIP checkpoint changed')
    encoder,_=clip.load(str(checkpoint),device='cpu',jit=False)
    encoder.eval()
    with torch.inference_mode():
        # The original test uses encode_text per prompt, without L2 normalization.
        embeddings=torch.cat([encoder.encode_text(clip.tokenize([p])).float() for p in prompts],dim=0)
    del encoder
    gc.collect()
    # Export's fake-tensor/autograd machinery requires ordinary tensors.
    return embeddings.clone().contiguous(),lock

class AndroidDFPIR(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,rgb,text_code):
        restored=self.model(rgb.permute(0,3,1,2).contiguous(),text_code)
        return restored.permute(0,2,3,1).contiguous()

def export_shuffle(self,img_featur,text_code):
    """Same batch-1 channel permutation as the author's advanced index.

    LiteRT Torch 0.9's layout pass mislabels advanced indexing's result as NHWC.
    A channel-axis index_select expresses the identical permutation explicitly.
    """
    img_feature2=img_featur
    text_code=self.linear_layer3(self.linear_layer1(text_code))
    _,soft_indices=torch.topk(text_code,k=2*self.dim)
    img_featur=self.conv1x1(img_featur)
    # Mobile contract has batch=1. index_select avoids an unnecessary expanded
    # 4D gather and the converter's invalid broadcast in that gather lowering.
    shuffled_img=torch.index_select(img_featur,1,soft_indices[0])
    q=self.conv_out(shuffled_img)
    att=self.select_attn(self.norm1(q),self.norm2(img_feature2))
    return att+self.ffn(self.norm3(att)),img_feature2

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--size',type=int,default=128)
    parser.add_argument('--bundle-android',action='store_true')
    args=parser.parse_args()
    if args.size<16 or args.size%8: parser.error('Size must be >=16 and divisible by 8')
    output=ROOT/'artifacts';output.mkdir(exist_ok=True)
    stem=f'dfpir_5d_{args.size}_fp32'
    report={'model':'DFPIR-5D','status':'started','mobile_mode':'Exact seven official CLIP text prompts, embeddings computed offline; image and text_code inputs remain separate','parity_tests':[]}
    try:
        torch.set_num_threads(4)
        torch.manual_seed(2026)
        prompts,prompt_source=official_prompts()
        embeddings,clip_lock=make_embeddings(prompts)
        model,source,checkpoint,legacy=load_dfpir()
        report.update(parameters=sum(p.numel() for p in model.parameters()),source_sha256=sha256(source),checkpoint_sha256=sha256(checkpoint),prompts=prompts,prompt_source_sha256=sha256(prompt_source),clip=clip_lock,legacy_unused_checkpoint_scalars=legacy)
        print('Strict DFPIR checkpoint load OK:',report['parameters'],'parameters',flush=True)
        wrapper=AndroidDFPIR(model).eval()
        index=np.arange(args.size**2).reshape(1,args.size,args.size,1)
        golden=((index*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
        samples=[golden,np.random.default_rng(2026).random(golden.shape,dtype=np.float32),np.zeros_like(golden)]
        references=[]
        with torch.inference_mode():
            for task in range(7):
                refs=[wrapper(torch.from_numpy(x),embeddings[task:task+1]).numpy() for x in samples]
                if not all(np.isfinite(y).all() for y in refs): raise RuntimeError('Non-finite PyTorch reference')
                references.append(refs)
                print('PyTorch reference prompt',task,prompts[task],flush=True)
        for block in model.modules():
            if block.__class__.__name__=='ch_shuffle_high_text':
                block.forward=types.MethodType(export_shuffle,block)
        adaptation=[]
        with torch.no_grad():
            for task in range(7):
                for sample,x in enumerate(samples):
                    y=wrapper(torch.from_numpy(x),embeddings[task:task+1]).numpy()
                    maximum=float(np.abs(y-references[task][sample]).max())
                    adaptation.append(maximum)
                    if maximum>1e-7: raise RuntimeError(f'Gather rewrite changed PyTorch output: {maximum}')
        report['export_adaptation']={'operation':'For fixed batch=1, replace advanced channel index with equivalent index_select; routing remains input dependent','pytorch_reference_max_abs_errors':adaptation}
        import litert_torch
        from ai_edge_litert.interpreter import Interpreter,OpResolverType
        start=time.perf_counter()
        print('Converting two-input DFPIR to TFLite…',flush=True)
        edge=litert_torch.convert(wrapper,(torch.from_numpy(golden),embeddings[0:1]))
        path=output/(stem+'.tflite')
        edge.export(str(path))
        report['conversion_seconds']=time.perf_counter()-start
        runtime=Interpreter(model_path=str(path),num_threads=4,experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        report['validation_backend']='builtin CPU, no default delegates'
        runtime.allocate_tensors()
        details=runtime.get_input_details()
        image_input=next(d for d in details if d['shape'].tolist()==list(golden.shape))
        text_input=next(d for d in details if d['shape'].tolist()==[1,512])
        result=runtime.get_output_details()[0]
        report['input_contract']=[{'shape':d['shape'].tolist(),'dtype':str(d['dtype']),'name':d['name']} for d in details]
        for task in range(7):
            for sample,(x,ref) in enumerate(zip(samples,references[task])):
                runtime.set_tensor(image_input['index'],x)
                runtime.set_tensor(text_input['index'],embeddings[task:task+1].numpy())
                runtime.invoke()
                actual=runtime.get_tensor(result['index'])
                delta=np.abs(actual-ref)
                row={'task':task,'sample':sample,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'passed':bool(np.isfinite(actual).all() and delta.mean()<=0.0005 and delta.max()<=0.002)}
                report['parity_tests'].append(row)
                print('Parity',row,flush=True)
        if not all(r['passed'] for r in report['parity_tests']): raise RuntimeError('DFPIR numerical parity failed')
        embedding_path=output/(stem+'.prompts.f32')
        embeddings.numpy().astype('<f4').tofile(embedding_path)
        golden_files=[]
        for task in range(7):
            p=output/f'{stem}.tflite.task{task}.output.f32'
            references[task][0].astype('<f4').tofile(p)
            golden_files.append(p.name)
        metadata={'format':1,'model_sha256':sha256(path),'kind':'image_text_512','use_xnnpack':False,'prompt_labels':LABELS,'prompts':prompts,'embeddings_file':embedding_path.name,'embedding_shape':[7,512],'golden_files':golden_files,'mode_note':report['mobile_mode']}
        metadata_path=output/(stem+'.tflite.json')
        metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        report.update(status='converted_and_parity_passed',bytes=path.stat().st_size,tflite_sha256=sha256(path),embeddings_sha256=sha256(embedding_path))
        files=[path,metadata_path,embedding_path,*[output/name for name in golden_files]]
        with zipfile.ZipFile(output/(stem+'.model.zip'),'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for p in files: archive.write(p,p.name)
        if args.bundle_android:
            assets=ROOT/'android/app/src/main/assets/models';assets.mkdir(parents=True,exist_ok=True)
            for p in files: shutil.copy2(p,assets/p.name)
        print('PASS:',path,flush=True)
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error)[:5000])
        raise
    finally:
        (output/(stem+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()

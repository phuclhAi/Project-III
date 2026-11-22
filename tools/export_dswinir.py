"""Export the author's available DSwinIR Rain100L model (not the missing 5D model).

Uses official NATTEN 0.17.1 CPU kernels as reference. Mobile neighborhood ops
are verified against those kernels; the otherwise missing config is checked
against the author's published output for an exact matching benchmark pair.
"""
import argparse,ast,copy,hashlib,json,sys,time,types
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from export_mirage import ROOT,sha256


def source_module(name,path,inject,remove):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module in remove)]
    for n in tree.body:
        if isinstance(n,ast.ClassDef):n.decorator_list=[]
    module=types.ModuleType(name);module.__file__=str(path);module.__dict__.update(inject);sys.modules[name]=module
    exec(compile(tree,str(path),'exec'),module.__dict__)
    return module


def load_dswinir(param_key='params_ema'):
    from timm.layers import LayerNorm2d
    # NATTEN 0.17.1 imports this annotation-only alias removed in PyTorch 2.9.
    # Restore its type definition without altering any native attention kernel.
    if not hasattr(torch.cuda,'_device_t'):
        from typing import Union
        torch.cuda._device_t=Union[torch.device,str,int,None]
    import natten
    path=ROOT/'models/DSwinIR/dswinir_single_rain.pth'
    state=torch.load(path,map_location='cpu',weights_only=True)[param_key]
    dim=state['patch_embed.proj.weight'].shape[0]
    groups=['encoder_level1','encoder_level2','encoder_level3','latent']
    blocks=[1+max(int(k.split('.')[1]) for k in state if k.startswith(g+'.')) for g in groups]
    heads=[state[g+'.0.attn.rpb_h1'].shape[0]*3 for g in groups]
    kernel=[(state[g+'.0.attn.rpb_h1'].shape[1]+1)//2 for g in groups]
    hidden=state['encoder_level1.0.ffn.project_in.weight'].shape[0]//2
    config={'dim':dim,'num_blocks':blocks,'heads':heads,'kernel_size':kernel,'ffn_expansion_factor':hidden/dim,
            'num_refinement_blocks':1+max(int(k.split('.')[1]) for k in state if k.startswith('refinement.'))}
    directory=ROOT/'third_party/DSwinIR/basicsr/archs'
    attention=source_module('official_dswinir_attention',directory/'deformable_self_attention.py',{'LayerNorm2d':LayerNorm2d},{'basicsr.archs.arch_util'})
    net=source_module('official_dswinir_arch',directory/'MSDeformableNAIR.py',{'LayerNorm2d':LayerNorm2d,'MSDeformableNeighborhoodAttention':attention.MSDeformableNeighborhoodAttention},{'basicsr.archs.arch_util','basicsr.utils.registry','deformable_self_attention'})
    model=net.MSDeformableNAIR(**config).eval();model.load_state_dict(state,strict=True)
    return model,attention,path,config,natten.__version__


class Neighborhood(nn.Module):
    def __init__(self,height,width,kernel,dilation):
        super().__init__();self.height=height;self.width=width;self.kernel=kernel
        half=kernel//2
        def start(i,length):
            di=i%dilation;ip=i//dilation;lp=(length+dilation-1)//dilation
            lp-=int(di>=dilation-((lp*dilation)-length))
            return (max(ip-half,0)+int(ip+half>=lp)*(lp-ip-half-1))*dilation+di
        def pb(i,length):
            if dilation==1:return half+int(i<half)*(half-i)+int(i+half>=length)*(length-i-1-half)
            if i-half*dilation<0:return kernel-1-i//dilation
            if i+half*dilation>=length:return (length-i-1)//dilation
            return half
        indices=[];bias=[]
        for y in range(height):
            for x in range(width):
                sy=start(y,height);sx=start(x,width);py=pb(y,height);px=pb(x,width)
                for ky in range(kernel):
                    for kx in range(kernel):
                        iy=sy+ky*dilation;ix=sx+kx*dilation
                        if not (0<=iy<height and 0<=ix<width):raise ValueError('Neighborhood too large for spatial size')
                        indices.append(iy*width+ix);bias.append((py+ky)*(2*kernel-1)+px+kx)
        self.register_buffer('indices',torch.tensor(indices,dtype=torch.int64))
        self.register_buffer('bias_indices',torch.tensor(bias,dtype=torch.int64))

    def qk(self,q,k,rpb):
        b,heads,h,w,c=q.shape;n=h*w;s=self.kernel**2
        gathered=torch.index_select(k.reshape(b*heads,n,c),1,self.indices).reshape(b*heads*n,s,c)
        result=torch.bmm(q.reshape(b*heads*n,1,c),gathered.transpose(1,2)).reshape(b*heads,n,s)
        if rpb is not None:
            bias=torch.index_select(rpb.reshape(heads,-1),1,self.bias_indices).reshape(heads,n,s)
            result=result+bias.repeat(b,1,1)
        return result.reshape(b,heads,h,w,s)

    def av(self,a,v):
        b,heads,h,w,c=v.shape;n=h*w;s=self.kernel**2
        gathered=torch.index_select(v.reshape(b*heads,n,c),1,self.indices).reshape(b*heads*n,s,c)
        return torch.bmm(a.reshape(b*heads*n,1,s),gathered).reshape(b,heads,h,w,c)


def check_neighborhood():
    from natten.functional import na2d_qk,na2d_av
    generator=torch.Generator().manual_seed(71);rows=[]
    with torch.no_grad():
        for kernel,dilation in [(7,1),(7,2),(9,1)]:
            shape=(1,2,16,18,16)
            q,k,v=[torch.randn(shape,generator=generator) for _ in range(3)]
            bias=torch.randn(2,2*kernel-1,2*kernel-1,generator=generator)
            operator=Neighborhood(16,18,kernel,dilation)
            expected=na2d_qk(q,k,kernel_size=kernel,dilation=dilation,rpb=bias,is_causal=False)
            actual=operator.qk(q,k,bias)
            qk_error=float((expected-actual).abs().max())
            a=expected.softmax(-1)
            expected_v=na2d_av(a,v,kernel_size=kernel,dilation=dilation,is_causal=False)
            av_error=float((expected_v-operator.av(a,v)).abs().max())
            row={'kernel':kernel,'dilation':dilation,'qk_max_abs_error':qk_error,'av_max_abs_error':av_error,'passed':qk_error<5e-5 and av_error<5e-5}
            rows.append(row);print('Official NATTEN CPU comparison',row,flush=True)
    if not all(r['passed'] for r in rows):raise RuntimeError('Mobile neighborhood differs from official NATTEN')
    return rows


def install_mobile_attention(model,module,size):
    height,width=(size,size) if isinstance(size,int) else size
    tree=ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MSDeformableNeighborhoodAttention')
    function=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward'))
    class Calls(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id in ('na2d_qk','na2d_av'):
                node.func=ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='mobile_'+node.func.id,ctx=ast.Load())
            return node
    function=Calls().visit(function);function.name='mobile_forward'
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),module.__file__,'exec'),module.__dict__)
    def qk(self,q,k,kernel_size,dilation,is_causal,rpb):
        kernel=kernel_size[0] if isinstance(kernel_size,tuple) else kernel_size
        return self.mobile_neighborhoods[f'{kernel}_{dilation}'].qk(q,k,rpb)
    def av(self,a,v,kernel_size,dilation,is_causal):
        kernel=kernel_size[0] if isinstance(kernel_size,tuple) else kernel_size
        return self.mobile_neighborhoods[f'{kernel}_{dilation}'].av(a,v)
    scales={'encoder_level1':1,'encoder_level2':2,'encoder_level3':4,'latent':8,'decoder_level3':4,'decoder_level2':2,'decoder_level1':1,'refinement':1}
    cache={}
    for name,layer in list(model.named_modules()):
        if layer.__class__.__name__!='MSDeformableNeighborhoodAttention':continue
        scale=scales[name.split('.')[0]];h,w=height//scale,width//scale;kernel=layer.kernel_size[0]
        operators={}
        for k,d in [(kernel,layer.dilation),(kernel,2),(kernel+2,layer.dilation)]:
            key=(h,w,k,d)
            if key not in cache:cache[key]=Neighborhood(h,w,k,d)
            operators[f'{k}_{d}']=cache[key]
        layer.mobile_neighborhoods=nn.ModuleDict(operators)
        layer.mobile_na2d_qk=types.MethodType(qk,layer);layer.mobile_na2d_av=types.MethodType(av,layer)
        layer.forward=types.MethodType(module.mobile_forward,layer)


def calibrate_author(model,module):
    folder=ROOT/'artifacts/dswinir-benchmark'
    image=np.asarray(Image.open(folder/'original-input.png').convert('RGB'),dtype=np.float32)/255
    reference=np.asarray(Image.open(folder/'author-output.png').convert('RGB'),dtype=np.float32)/255
    tensor=torch.from_numpy(image).permute(2,0,1).unsqueeze(0);h,w=image.shape[:2]
    rows=[];selection=None
    with torch.no_grad():
        for window,padding in [(s,p) for s in (8,16,32,64) for p in ('reflect','mirror')]:
            ph,pw=(-h)%window,(-w)%window
            if padding=='reflect':padded=F.pad(tensor,(0,pw,0,ph),mode='reflect')
            else:
                padded=torch.cat([tensor,tensor.flip([2])],2)[:,:,:h+ph,:]
                padded=torch.cat([padded,padded.flip([3])],3)[:,:,:,:w+pw]
            install_mobile_attention(model,module,padded.shape[2:])
            model.global_residual=True
            print('Author calibration with native-validated ops, padding',window,padding,flush=True)
            raw=model(padded)[:,:,:h,:w]
            for residual in (True,False):
                output=(raw if residual else raw-tensor).clamp(0,1)[0].permute(1,2,0).numpy()
                delta=np.abs(output-reference)
                row={'padding_multiple':window,'padding':padding,'global_residual':residual,'mae_vs_author_png':float(delta.mean()),'max_abs_error_vs_author_png':float(delta.max()),'passed':bool(delta.mean()<=1/255 and delta.max()<=2/255)}
                rows.append(row);print('Author PNG comparison',row,flush=True)
                if row['passed']:selection=row;break
            if selection:break
    if selection is None:raise RuntimeError('Cannot establish matching author inference config; do not export')
    model.global_residual=selection['global_residual']
    return rows,selection


class RGB(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model(x.permute(0,3,1,2).contiguous()).permute(0,2,3,1).contiguous()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4)
    stem='dswinir_single_rain_128_fp32';out=ROOT/'artifacts'
    report={'model':'DSwinIR Rain100L single-task','table_iii_5d_checkpoint_verified':False,'status':'started','parity_tests':[]}
    try:
        model,module,checkpoint,config,natten_version=load_dswinir()
        report.update(checkpoint_sha256=sha256(checkpoint),strict_checkpoint_loaded=True,parameters=sum(p.numel() for p in model.parameters()),inferred_weight_shape_config=config,natten_version=natten_version,
                      missing_layernorm_substitution='timm.layers.LayerNorm2d: default eps=1e-6 in offset branches; source explicitly sets eps=1e-5 in the other norm layers; validated against published author PNG',
                      pytorch_version=torch.__version__,natten_compatibility_shim='Restore removed annotation-only torch.cuda._device_t alias; native attention kernels unchanged')
        print('Native DSwinIR strict load',config,report['parameters'],flush=True)
        report['neighborhood_operator_tests']=check_neighborhood()
        report['checkpoint_param_key']='params_ema'
        wrapper=RGB(model).eval()
        i=np.arange(128**2).reshape(1,128,128,1);golden=((i*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
        samples=[golden,np.random.default_rng(2026).random(golden.shape,dtype=np.float32),np.zeros_like(golden)]
        references=[]
        with torch.no_grad():
            for sample,x in enumerate(samples):references.append(wrapper(torch.from_numpy(x)).numpy());print('Native reference',sample,flush=True)
        install_mobile_attention(model,module,128)
        report['mobile_rewrite_tests']=[]
        with torch.no_grad():
            for sample,(x,ref) in enumerate(zip(samples,references)):
                actual=wrapper(torch.from_numpy(x)).numpy();delta=np.abs(actual-ref)
                row={'sample':sample,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'passed':bool(np.isfinite(actual).all() and delta.max()<=.0001)}
                report['mobile_rewrite_tests'].append(row);print('Mobile ops vs native',row,flush=True)
        if not all(r['passed'] for r in report['mobile_rewrite_tests']):raise RuntimeError('Mobile rewrite changed native DSwinIR output')
        # Whole-network native checks above establish the rewrite before using
        # its faster kernels to identify the missing author padding config.
        # Original CPU NATTEN was built without optimization and is very slow
        # on the full 481x321 author image; no parity threshold is relaxed.
        report['author_calibration_backend']='Mobile operators, after official NATTEN operator tests and three whole-network native checks'
        report['author_png_tests'],report['author_config_selection']=calibrate_author(model,module)
        if not model.global_residual:raise RuntimeError('Author requires a different residual config; regenerate native references for that config before exporting')
        install_mobile_attention(model,module,128)
        report['status']='mobile_pytorch_parity_passed'
        if args.probe_only:return
        import litert_torch
        from ai_edge_litert.interpreter import Interpreter
        start=time.perf_counter();edge=litert_torch.convert(wrapper,(torch.from_numpy(golden),))
        path=out/(stem+'.tflite');edge.export(str(path));report['conversion_seconds']=time.perf_counter()-start
        runtime=Interpreter(model_path=str(path),num_threads=4);runtime.allocate_tensors()
        inp=runtime.get_input_details()[0]['index'];result=runtime.get_output_details()[0]['index']
        for sample,(x,ref) in enumerate(zip(samples,references)):
            runtime.set_tensor(inp,x);runtime.invoke();actual=runtime.get_tensor(result);delta=np.abs(actual-ref)
            row={'sample':sample,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'passed':bool(np.isfinite(actual).all() and delta.mean()<=.0005 and delta.max()<=.002)}
            report['parity_tests'].append(row);print('TFLite vs native',row,flush=True)
        if not all(r['passed'] for r in report['parity_tests']):raise RuntimeError('TFLite differs from native DSwinIR')
        references[0].astype('<f4').tofile(out/(stem+'.tflite.output.f32'))
        report.update(status='converted_and_parity_passed',tflite_sha256=sha256(path),bytes=path.stat().st_size,mode='Official Rain100L-only checkpoint, not the five-task setting')
        from package_model import package_rgb
        package_rgb(path,report)
    except Exception as error:report.update(status='blocked_export',error_type=type(error).__name__,error=str(error)[:5000]);raise
    finally:(out/(stem+'.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

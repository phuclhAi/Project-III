"""Experimental faithful dense export of the author's stochastic Cat-AIR demo.

The public demo seeds inference. This probe uses CPU seed 0, captures the exact
Gumbel noise, and retains image-dependent routing/counts as tensors. Dense
attention computes extra windows but applies the original keep/drop decisions.
It never traces a routing decision from one image into a constant graph.
The demo checkpoint's Table III five-task identity remains unverified.
"""
import argparse
import importlib.util
import json
import sys
import time
import types
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from export_mirage import ROOT, sha256


def load_model():
    source=ROOT/'third_party/Cat-AIR-HF/net/mask_spatial_mixer_channel_easyshallow_harddeep_twomore_prompt.py'
    spec=importlib.util.spec_from_file_location('official_catair_dense',source)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    model=module.SpatialMixerChannelEasyShallowHardDeepTwoMorePrompt(
        inp_channels=3,out_channels=3,dim=48,num_blocks=[2,4,4,4],num_refinement_blocks=4,
        channel_heads=[1,1,1,1],spatial_heads=[1,2,4,8],overlap_ratio=.5,dim_head=16,
        ratio=.5,window_size=8,bias=False,ffn_expansion_factor=2.66,
        LayerNorm_type='WithBias',dual_pixel_task=False,scale=1,prompt=True,hard_ratio=.5)
    checkpoint=ROOT/'models/Cat-AIR/cat_air_demo.ckpt'
    data=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(data['ema_model_state_dict'],strict=True)
    return model.eval(),source,checkpoint


class AndroidCatAIR(nn.Module):
    def __init__(self,model): super().__init__();self.model=model
    def forward(self,rgb):
        image=rgb.permute(0,3,1,2).contiguous()
        h,w=image.shape[2:]
        # Mirror extension exactly matches the author's demo, including an extra
        # block when the input size is already divisible by 64.
        padded=torch.cat([image,image.flip([2])],2)[:,:,:((h//64+1)*64),:]
        padded=torch.cat([padded,padded.flip([3])],3)[:,:,:,:((w//64+1)*64)]
        output,_=self.model(padded,training=False)
        return output[:,:,:h,:w].permute(0,2,3,1).contiguous()


def dense_predictor(self,input_x,mask=None,ratio=.5,training=False):
    x=self.in_conv(input_x)
    sa=self.out_SA(x)
    x=rearrange(x.mean(1,keepdim=True),'b c (h dh) (w dw) -> b (h w) (dh dw c)',dh=self.window_size,dw=self.window_size)
    score=self.out_mask(x)
    gumbel=(score+self.seeded_gumbel).softmax(dim=2).argmax(dim=2)
    hard=(gumbel==0).to(score.dtype).unsqueeze(2)
    n=score.shape[1]
    keep=torch.ones_like(hard.mean((0,1)))*n if self.ratio==1 else torch.clamp(torch.trunc(n*hard.mean((0,1))*2*self.ratio),max=n)
    order=torch.argsort(score[:,:,0],dim=1,descending=True)
    ranks=torch.argsort(order,dim=1)
    selected=(ranks<keep).to(score.dtype).unsqueeze(2)
    return selected,sa


def dense_mixer(self,x,condition_global=None,mask=None,training=False):
    b,c,h,w=x.shape
    qs=self.proj_q(x);ks=self.proj_k(x);vs=self.proj_v(x)
    condition=torch.stack(torch.meshgrid(torch.linspace(-1,1,self.window_size),torch.linspace(-1,1,self.window_size),indexing='ij')).type_as(x).unsqueeze(0).repeat(b,1,h//self.window_size,w//self.window_size)
    routing=torch.cat([vs,condition],1) if condition_global is None else torch.cat([vs,condition_global,condition],1)
    selected,sa=self.route(routing,ratio=self.ratio,training=False)
    easy=vs*sa
    qs=rearrange(qs,'b c (h p1) (w p2) -> (b h w) (p1 p2) c',p1=self.window_size,p2=self.window_size)
    ks,vs=[rearrange(self.unfold(t),'b (c j) i -> (b i) j c',c=self.inner_dim) for t in (ks,vs)]
    qs,ks,vs=[rearrange(t,'b n (head c) -> (b head) n c',head=self.num_heads) for t in (qs,ks,vs)]
    qs=qs*self.scale
    attention=(qs@ks.transpose(-2,-1))+self.rel_pos_emb(qs)
    hard=attention.softmax(dim=-1)@vs
    hard=rearrange(hard,'(b h w head) (p1 p2) c -> b (h w) (p1 p2 head c)',b=b,head=self.num_heads,h=h//self.window_size,w=w//self.window_size,p1=self.window_size,p2=self.window_size)
    easy=rearrange(easy,'b c (h dh) (w dw) -> b (h w) (dh dw c)',dh=self.window_size,dw=self.window_size)
    out=torch.where(selected.bool(),hard,easy)
    out=rearrange(out,'b (h w) (dh dw c) -> b c (h dh) (w dw)',h=h//self.window_size,w=w//self.window_size,dh=self.window_size,dw=self.window_size)
    return self.project_out(out),selected


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4)
    output=ROOT/'artifacts';stem='catair_demo_seed0_128_fp32'
    report={'model':'Cat-AIR official HF EMA demo','table_iii_5d_checkpoint_verified':False,'status':'started',
            'mode':'CPU seed 0 stochastic inference, public demo mirror padding; tensor routing with dense attention',
            'adaptation_tests':[],'parity_tests':[]}
    try:
        model,source,checkpoint=load_model();wrapper=AndroidCatAIR(model).eval()
        report.update(source_sha256=sha256(source),checkpoint_sha256=sha256(checkpoint),parameters=sum(p.numel() for p in model.parameters()))
        i=np.arange(128**2).reshape(1,128,128,1)
        golden=((i*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
        samples=[golden,np.random.default_rng(2026).random(golden.shape,dtype=np.float32),np.zeros_like(golden)]
        references=[];noise_sets=[]
        original=F.gumbel_softmax
        for sample,x in enumerate(samples):
            noises=[]
            def capture(logits,tau=1,hard=False,eps=1e-10,dim=-1):
                before=torch.get_rng_state();result=original(logits,tau=tau,hard=hard,eps=eps,dim=dim);after=torch.get_rng_state()
                torch.set_rng_state(before)
                noise=-torch.empty_like(logits).exponential_().log()
                torch.set_rng_state(after)
                check=(logits+noise).softmax(dim=dim).argmax(dim=dim,keepdim=True)
                expected=torch.zeros_like(logits).scatter_(dim,check,1.)
                if not torch.equal(result,expected): raise RuntimeError('Gumbel capture mismatch')
                noises.append(noise.clone());return result
            try:
                F.gumbel_softmax=capture;torch.manual_seed(0)
                with torch.no_grad(): references.append(wrapper(torch.from_numpy(x)).numpy())
            finally: F.gumbel_softmax=original
            noise_sets.append(noises)
            print('Original seeded inference',sample,'routing layers',len(noises),flush=True)
        routes=[m for m in model.modules() if m.__class__.__name__=='PredictorLG']
        if len(routes)!=len(noise_sets[0]): raise RuntimeError('Unexpected routing call count/order')
        for sample_noises in noise_sets[1:]:
            if not all(torch.equal(a,b) for a,b in zip(sample_noises,noise_sets[0])): raise RuntimeError('Image-dependent RNG sequence; cannot use constant noise')
        for route,noise in zip(routes,noise_sets[0]):
            route.register_buffer('seeded_gumbel',noise);route.forward=types.MethodType(dense_predictor,route)
        for layer in model.modules():
            if layer.__class__.__name__=='CAMixer': layer.forward=types.MethodType(dense_mixer,layer)
        with torch.no_grad():
            for sample,(x,ref) in enumerate(zip(samples,references)):
                actual=wrapper(torch.from_numpy(x)).numpy();delta=np.abs(actual-ref)
                row={'sample':sample,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'passed':bool(np.isfinite(actual).all() and delta.max()<.0001)}
                report['adaptation_tests'].append(row);print('Dense vs original',row,flush=True)
        if not all(r['passed'] for r in report['adaptation_tests']): raise RuntimeError('Dense seeded rewrite is not equivalent; do not export')
        report['status']='dense_pytorch_parity_passed'
        if args.probe_only: return
        import litert_torch
        from ai_edge_litert.interpreter import Interpreter
        start=time.perf_counter();edge=litert_torch.convert(wrapper,(torch.from_numpy(golden),))
        path=output/(stem+'.tflite');edge.export(str(path));report['conversion_seconds']=time.perf_counter()-start
        runtime=Interpreter(model_path=str(path),num_threads=4);runtime.allocate_tensors()
        inp=runtime.get_input_details()[0];out=runtime.get_output_details()[0]
        for sample,(x,ref) in enumerate(zip(samples,references)):
            runtime.set_tensor(inp['index'],x);runtime.invoke();actual=runtime.get_tensor(out['index']);delta=np.abs(actual-ref)
            row={'sample':sample,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'passed':bool(np.isfinite(actual).all() and delta.mean()<=.0005 and delta.max()<=.002)}
            report['parity_tests'].append(row);print('TFLite vs original',row,flush=True)
        if not all(r['passed'] for r in report['parity_tests']): raise RuntimeError('TFLite parity failed')
        references[0].astype('<f4').tofile(output/(stem+'.tflite.output.f32'))
        report.update(status='converted_and_parity_passed',bytes=path.stat().st_size,tflite_sha256=sha256(path))
    except Exception as e:
        report.update(status='blocked_export',error_type=type(e).__name__,error=str(e)[:5000]);raise
    finally:
        (output/(stem+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__': main()

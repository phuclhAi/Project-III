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


def sorted_predictor(self,input_x,mask=None,ratio=.5,training=False):
    x=self.in_conv(input_x);sa=self.out_SA(x)
    x=rearrange(x.mean(1,keepdim=True),'b c (h dh) (w dw) -> b (h w) (dh dw c)',dh=self.window_size,dw=self.window_size)
    score=self.out_mask(x)
    hard=((score+self.seeded_gumbel).softmax(dim=2).argmax(dim=2)==0).to(score.dtype).unsqueeze(2)
    n=score.shape[1]
    keep=torch.ones_like(hard.mean((0,1)))*n if self.ratio==1 else torch.clamp(torch.trunc(n*hard.mean((0,1))*2*self.ratio),max=n)
    order=torch.argsort(score[:,:,0],dim=1,descending=True)
    ranks=torch.argsort(order,dim=1)
    return (ranks<keep).to(score.dtype).unsqueeze(2),sa,order


def sorted_dense_mixer(self,x,condition_global=None,mask=None,training=False):
    """Compute all windows in the same score order as the author's sparse path."""
    b,c,h,w=x.shape
    qs=self.proj_q(x);ks=self.proj_k(x);vs=self.proj_v(x)
    condition=torch.stack(torch.meshgrid(torch.linspace(-1,1,self.window_size),torch.linspace(-1,1,self.window_size),indexing='ij')).type_as(x).unsqueeze(0).repeat(b,1,h//self.window_size,w//self.window_size)
    routing=torch.cat([vs,condition],1) if condition_global is None else torch.cat([vs,condition_global,condition],1)
    selected,sa,order=self.route(routing,ratio=self.ratio,training=False)
    easy=rearrange(vs*sa,'b c (h dh) (w dw) -> b (h w) (dh dw c)',dh=self.window_size,dw=self.window_size)
    qs=rearrange(qs,'b c (h p1) (w p2) -> b (h w) (p1 p2 c)',p1=self.window_size,p2=self.window_size)
    ks,vs=[rearrange(self.unfold(t),'b (c j) i -> b i (j c)',c=self.inner_dim) for t in (ks,vs)]
    qs,ks,vs=[torch.index_select(t,1,order[0]) for t in (qs,ks,vs)]
    qs,ks,vs=[rearrange(t,'b n (j c) -> (b n) j c',c=self.inner_dim) for t in (qs,ks,vs)]
    qs,ks,vs=[rearrange(t,'b n (head c) -> (b head) n c',head=self.num_heads) for t in (qs,ks,vs)]
    qs=qs*self.scale;attention=qs@ks.transpose(-2,-1)
    attention+=self.rel_pos_emb(qs)
    hard=attention.softmax(dim=-1)@vs
    hard=rearrange(hard,'(b n head) (p1 p2) c -> b n (p1 p2 head c)',b=b,head=self.num_heads,p1=self.window_size,p2=self.window_size)
    out=torch.where(torch.index_select(selected,1,order[0]).bool(),hard,torch.index_select(easy,1,order[0]))
    out=torch.index_select(out,1,torch.argsort(order[0]))
    out=rearrange(out,'b (h w) (dh dw c) -> b c (h dh) (w dw)',h=h//self.window_size,w=w//self.window_size,dh=self.window_size,dw=self.window_size)
    return self.project_out(out),selected


def gather_relpos(self,q):
    """Same relative logits as the author, without problematic expanded 5D views."""
    grid=rearrange(q,'b (x y) c -> b x y c',x=self.block_size)
    width=torch.einsum('b x y d,r d -> b x y r',grid,self.rel_width)
    width=rearrange(width,'b x y r -> b (x y) r')
    height=torch.einsum('b x y d,r d -> b x y r',grid.permute(0,2,1,3),self.rel_height)
    height=rearrange(height,'b y x r -> b (x y) r')
    # Flatten query-position/relative-index together. This avoids replicating
    # [64,144] indices for every window/head during converter constant folding.
    width=torch.index_select(width.reshape(q.shape[0],-1),1,self.width_flat_indices).reshape(q.shape[0],self.block_size**2,-1)
    height=torch.index_select(height.reshape(q.shape[0],-1),1,self.height_flat_indices).reshape(q.shape[0],self.block_size**2,-1)
    if self.width_has_padding:width=torch.where(self.width_valid,width,0.)
    if self.height_has_padding:height=torch.where(self.height_valid,height,0.)
    return width+height


def prepare_gather_relpos(layer):
    module=sys.modules[layer.__class__.__module__]
    block=layer.block_size
    ids=torch.arange(1,layer.rel_width.shape[0]+1,dtype=torch.float32).view(-1,1)
    dummy=torch.ones(1,block,block,1)
    relative=module.relative_logits_1d(dummy,ids)
    wi=rearrange(relative,'b x i y j -> b (x y) (i j)')[0].long()-1
    hi=rearrange(relative,'b x i y j -> b (y x) (j i)')[0].long()-1
    base=torch.arange(block*block)[:,None]*layer.rel_width.shape[0]
    layer.register_buffer('width_flat_indices',(base+wi.clamp_min(0)).flatten().contiguous())
    layer.register_buffer('height_flat_indices',(base+hi.clamp_min(0)).flatten().contiguous())
    layer.width_has_padding=bool((wi<0).any());layer.height_has_padding=bool((hi<0).any())
    layer.register_buffer('width_valid',(wi>=0).unsqueeze(0));layer.register_buffer('height_valid',(hi>=0).unsqueeze(0))
    errors=[]
    with torch.no_grad():
        for batch in (1,19):
            q=torch.rand(batch,block*block,layer.rel_width.shape[1],generator=torch.Generator().manual_seed(281))
            reference=layer(q);actual=gather_relpos(layer,q)
            error=float((reference-actual).abs().max());errors.append(error)
            if error!=0:raise RuntimeError(f'Relative-logit rewrite differs from original: {error}')
    layer.forward=types.MethodType(gather_relpos,layer)
    return errors


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe-only',action='store_true');parser.add_argument('--sorted-dense',action='store_true');parser.add_argument('--keep-source-layout',action='store_true');parser.add_argument('--gather-relpos',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4)
    output=ROOT/'artifacts';stem='catair_demo_seed0_128_fp32'+('_sorted' if args.sorted_dense else '')+('_gather' if args.gather_relpos else '')+('_nchw' if args.keep_source_layout else '')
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
            route.register_buffer('seeded_gumbel',noise);route.forward=types.MethodType(sorted_predictor if args.sorted_dense else dense_predictor,route)
        for layer in model.modules():
            if layer.__class__.__name__=='CAMixer': layer.forward=types.MethodType(sorted_dense_mixer if args.sorted_dense else dense_mixer,layer)
        if args.gather_relpos:
            report['relative_logits_rewrite_errors']=[prepare_gather_relpos(layer) for layer in model.modules() if layer.__class__.__name__=='RelPosEmb']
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
        from litert_torch._convert import core
        original_passes=core._run_convert_passes
        if args.keep_source_layout:
            def preserve_layout(program):
                program=core.generative_fx_passes.run_generative_passes(program)
                return core.fx_infra.run_passes(program,[core.fx_passes.EliminateDeadCodePass(),core.fx_passes.CanonicalizePass(),core.fx_passes.BuildAtenCompositePass(),core.fx_passes.RemoveNonUserOutputsPass(),core.fx_passes.CastInputsBf16ToF32Pass()])
            core._run_convert_passes=preserve_layout
            report['converter_layout_optimization']=False
        start=time.perf_counter()
        try:edge=litert_torch.convert(wrapper,(torch.from_numpy(golden),))
        finally:core._run_convert_passes=original_passes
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

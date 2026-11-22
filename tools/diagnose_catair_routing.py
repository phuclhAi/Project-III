"""Locate the first numerical/routing mismatch in the seeded dense Cat-AIR probe."""
import json,types
import numpy as np
import torch
from torch.nn import functional as F
from export_catair import load_model,AndroidCatAIR,dense_predictor,dense_mixer,ROOT

def main():
    torch.set_num_threads(4)
    model,_,_=load_model();wrapper=AndroidCatAIR(model).eval()
    routes=[(name,m) for name,m in model.named_modules() if m.__class__.__name__=='PredictorLG']
    mixers=[(name,m) for name,m in model.named_modules() if m.__class__.__name__=='CAMixer']
    saved={};handles=[];noises=[]
    def route_hook(name):
        def hook(module,args,result):
            mask=result[0];n=mask[0].shape[1]+mask[1].shape[1]
            selection=torch.zeros(1,n,1)
            selection.scatter_(1,mask[0].unsqueeze(2),1.)
            saved[name]={'input':args[0].detach().clone(),'selected':selection,'keep':mask[0].shape[1]}
        return hook
    for name,m in routes:handles.append(m.register_forward_hook(route_hook(name)))
    for name,m in mixers:handles.append(m.register_forward_hook(lambda module,args,result,name=name:saved.update({name:{'output':result[0].detach().clone()}})))
    original=F.gumbel_softmax
    def capture(logits,*args,**kwargs):
        before=torch.get_rng_state();result=original(logits,*args,**kwargs);after=torch.get_rng_state()
        torch.set_rng_state(before);noises.append(-torch.empty_like(logits).exponential_().log());torch.set_rng_state(after)
        return result
    sample=torch.zeros(1,128,128,3)
    try:
        F.gumbel_softmax=capture;torch.manual_seed(0)
        with torch.no_grad():reference=wrapper(sample)
    finally:
        F.gumbel_softmax=original
        for h in handles:h.remove()
    rows=[]
    with torch.no_grad():
        for (name,m),noise in zip(routes,noises):
            m.register_buffer('seeded_gumbel',noise.clone())
            local,_=dense_predictor(m,saved[name]['input'])
            row={'layer':name,'original_keep':saved[name]['keep'],'local_dense_keep':int(local.sum()),'local_selection_mismatches':int((local!=saved[name]['selected']).sum())}
            rows.append(row)
            print('Local route',row,flush=True)
            m.forward=types.MethodType(dense_predictor,m)
    handles=[]
    def compare_hook(name):
        def hook(module,args,result):
            target=saved[name]
            if 'selected' in target:
                row={'layer':name,'input_max_error':float((args[0]-target['input']).abs().max()),'original_keep':target['keep'],'dense_keep':int(result[0].sum()),'selection_mismatches':int((result[0]!=target['selected']).sum())}
            else:row={'layer':name,'output_max_error':float((result[0]-target['output']).abs().max())}
            rows.append(row);print('Sequential',row,flush=True)
        return hook
    for name,m in routes:handles.append(m.register_forward_hook(compare_hook(name)))
    for name,m in mixers:
        m.forward=types.MethodType(dense_mixer,m);handles.append(m.register_forward_hook(compare_hook(name)))
    with torch.no_grad():actual=wrapper(sample)
    for h in handles:h.remove()
    report={'sample':'zeros','rows':rows,'max_abs_error':float((actual-reference).abs().max())}
    (ROOT/'artifacts/catair-routing-diagnosis.json').write_text(json.dumps(report,indent=2))
    print('Total maximum error',report['max_abs_error'],flush=True)

if __name__=='__main__':main()

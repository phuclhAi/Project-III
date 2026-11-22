"""Validate a portable Cat-AIR graph against original CPU-seed-0 inference."""
import json,time
from pathlib import Path
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter,OpResolverType
from export_catair import load_model,AndroidCatAIR
from export_mirage import ROOT,sha256

def main():
    torch.set_num_threads(4);folder=ROOT/'artifacts';stem='catair_demo_seed0_128_fp32_mobile'
    path=folder/(stem+'.tflite')
    prior=json.loads((folder/'catair_demo_seed0_128_fp32_sorted_gather.json').read_text())
    if not all(r['passed'] for r in prior['adaptation_tests']) or len(prior['adaptation_tests'])!=3:raise ValueError('Prior mobile PyTorch adaptation did not pass')
    report={k:v for k,v in prior.items() if k not in ('status','error','error_type','parity_tests','conversion_seconds')}
    report.update(status='validating_portable_sort',parity_tests=[],sort_rewrite=json.loads(path.with_suffix('.sort-rewrite.json').read_text()),tflite_sha256=sha256(path),bytes=path.stat().st_size)
    try:
        model,_,_=load_model();original=AndroidCatAIR(model).eval()
        i=np.arange(128**2).reshape(1,128,128,1)
        golden=((i*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
        samples=[golden,np.random.default_rng(2026).random(golden.shape,dtype=np.float32),np.zeros_like(golden)]
        references=[]
        for n,x in enumerate(samples):
            torch.manual_seed(0)
            with torch.no_grad():references.append(original(torch.from_numpy(x)).numpy())
            print('Original reference',n,flush=True)
        del original,model
        passed_backends=[]
        for name,resolver in [('xnnpack',OpResolverType.AUTO),('builtin',OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)]:
            runtime=Interpreter(model_path=str(path),num_threads=4,experimental_op_resolver_type=resolver);runtime.allocate_tensors()
            inp=runtime.get_input_details()[0]['index'];out=runtime.get_output_details()[0]['index']
            rows=[]
            for n,(x,reference) in enumerate(zip(samples,references)):
                start=time.perf_counter();runtime.set_tensor(inp,x);runtime.invoke();actual=runtime.get_tensor(out);delta=np.abs(actual-reference)
                row={'backend':name,'sample':n,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'seconds':time.perf_counter()-start,
                     'passed':bool(np.isfinite(actual).all() and delta.mean()<=.0005 and delta.max()<=.002)}
                rows.append(row);report['parity_tests'].append(row);print(row,flush=True)
            del runtime
            if all(r['passed'] for r in rows):passed_backends.append(name)
        if not passed_backends:raise RuntimeError('Portable graph failed original PyTorch parity on both CPU backends')
        selected=passed_backends[0];report.update(status='converted_and_parity_passed',selected_backend=selected,use_xnnpack=selected=='xnnpack')
        references[0].astype('<f4').tofile(Path(str(path)+'.output.f32'))
    except Exception as error:report.update(status='blocked_export',error_type=type(error).__name__,error=str(error));raise
    finally:(folder/(stem+'.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

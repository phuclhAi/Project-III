"""Verify all seven official prompts with the builtin CPU TFLite interpreter."""
import json
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter,OpResolverType
from export_dfpir import ROOT,AndroidDFPIR,load_dfpir,sha256

def main():
    torch.set_num_threads(4)
    stem='dfpir_5d_128_fp32'
    conversion=json.loads((ROOT/'research/reports'/(stem+'.json')).read_text())
    path=ROOT/'artifacts'/(stem+'.tflite')
    vectors=ROOT/'artifacts'/(stem+'.prompts.f32')
    if sha256(path)!=conversion['tflite_sha256'] or sha256(vectors)!=conversion['embeddings_sha256']:
        raise RuntimeError('Model or CLIP embedding checksum mismatch')
    embeddings=np.fromfile(vectors,dtype='<f4').reshape(7,512).copy()
    model,source,checkpoint,_=load_dfpir()
    if sha256(checkpoint)!=conversion['checkpoint_sha256'] or sha256(source)!=conversion['source_sha256']:
        raise RuntimeError('Original model/checkpoint changed')
    original=AndroidDFPIR(model).eval()
    i=np.arange(128**2).reshape(1,128,128,1)
    golden=((i*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
    samples=[golden,np.random.default_rng(2026).random(golden.shape,dtype=np.float32),np.zeros_like(golden)]
    runtime=Interpreter(model_path=str(path),num_threads=4,experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    runtime.allocate_tensors()
    details=runtime.get_input_details()
    image=next(d for d in details if len(d['shape'])==4)['index']
    text=next(d for d in details if d['shape'].tolist()==[1,512])['index']
    output=runtime.get_output_details()[0]['index']
    rows=[]
    with torch.no_grad():
        for task in range(7):
            for sample,x in enumerate(samples):
                ref=original(torch.from_numpy(x),torch.from_numpy(embeddings[task:task+1])).numpy()
                runtime.set_tensor(image,x);runtime.set_tensor(text,embeddings[task:task+1]);runtime.invoke()
                actual=runtime.get_tensor(output);delta=np.abs(actual-ref)
                row={'task':task,'sample':sample,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),'passed':bool(np.isfinite(actual).all() and delta.mean()<=.0005 and delta.max()<=.002)}
                rows.append(row);print(row,flush=True)
    report={'model':'DFPIR-5D','backend':'builtin CPU, four threads, no default delegates','model_sha256':sha256(path),'parity_tests':rows,'all_passed':all(row['passed'] for row in rows)}
    (ROOT/'research/reports/dfpir-builtin-pc-parity.json').write_text(json.dumps(report,indent=2))
    if not report['all_passed']:raise RuntimeError('Builtin CPU parity failure')

if __name__=='__main__':main()

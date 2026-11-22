"""Compare the original seeded author demo and TFLite on five public examples."""
import argparse,json,urllib.request
from pathlib import Path
from export_mirage import ROOT,sha256

REVISION='a80057a7811dd2f73c9531d23b2e8c0b7e805ff0'
FILES={'noise':'noisy_0000.png','rain':'rain-001.png','haze':'hazy-01.jpg',
       'blur':'blur1.png','low_light':'lowlight1.png'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download-only',action='store_true')
    parser.add_argument('--model',type=Path,default=ROOT/'artifacts/catair_demo_seed0_128_fp32_sorted_gather.tflite')
    args=parser.parse_args();folder=ROOT/'artifacts/catair-examples';folder.mkdir(exist_ok=True)
    sources=[]
    for task,name in FILES.items():
        url=f'https://huggingface.co/spaces/jiachenjiang/Cat-AIR/resolve/{REVISION}/test_images/{name}'
        path=folder/name
        if not path.exists():
            with urllib.request.urlopen(url,timeout=60) as response:content=response.read(20000001)
            if len(content)>20000000:raise ValueError('Unexpectedly large example')
            path.write_bytes(content)
        sources.append({'task':task,'filename':name,'source':url,'sha256':sha256(path)})
    (folder/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    if args.download_only:print('Downloaded five pinned author examples.');return
    import numpy as np
    import torch
    from PIL import Image
    from ai_edge_litert.interpreter import Interpreter,OpResolverType
    from export_catair import load_model,AndroidCatAIR
    torch.set_num_threads(4);model,_,_=load_model();original=AndroidCatAIR(model).eval()
    cases=[]
    for source in sources:
        image=Image.open(folder/source['filename']).convert('RGB');side=min(image.size)
        x0,y0=(image.width-side)//2,(image.height-side)//2
        image=image.crop((x0,y0,x0+side,y0+side)).resize((128,128),Image.Resampling.BILINEAR)
        x=np.asarray(image,dtype=np.float32)[None]/np.float32(255)
        torch.manual_seed(0)
        with torch.no_grad():reference=original(torch.from_numpy(x)).numpy()
        cases.append((source,x,reference));print('Native reference:',source['task'],flush=True)
    del original,model
    rows=[]
    for backend,resolver in [('xnnpack',OpResolverType.AUTO),('builtin',OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)]:
        runtime=Interpreter(model_path=str(args.model),num_threads=4,experimental_op_resolver_type=resolver)
        runtime.allocate_tensors();inp=runtime.get_input_details()[0]['index'];out=runtime.get_output_details()[0]['index']
        for source,x,reference in cases:
            runtime.set_tensor(inp,x);runtime.invoke();actual=runtime.get_tensor(out);delta=np.abs(actual-reference)
            row={'task':source['task'],'backend':backend,'mae':float(delta.mean()),'max_abs_error':float(delta.max()),
                 'passed':bool(np.isfinite(actual).all() and delta.mean()<=.0005 and delta.max()<=.002)}
            rows.append(row);print(row,flush=True)
        del runtime
    report={'tflite_sha256':sha256(args.model),'sources':sources,'tests':rows,
            'preprocessing':'RGB center square crop, bilinear resize 128x128; original public-demo mirror padding and CPU seed 0',
            'scope':'Runtime parity only, not PSNR/SSIM or reproduction of the Table III checkpoint.'}
    (ROOT/'artifacts/catair-author-example-parity.json').write_text(json.dumps(report,indent=2)+'\n')
    if not any(all(r['passed'] for r in rows if r['backend']==b) for b in ('xnnpack','builtin')):raise RuntimeError('Neither CPU backend matches all five author examples')

if __name__=='__main__':main()

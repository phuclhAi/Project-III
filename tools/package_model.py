"""Package a verified one-input RGB model for Android's document picker."""
import argparse
import json
import zipfile
from pathlib import Path
from export_mirage import ROOT, sha256

def package_rgb(model,report):
    if report.get('status')!='converted_and_parity_passed' or sha256(model)!=report['tflite_sha256']:
        raise ValueError('Model must have a matching successful parity report')
    golden=Path(str(model)+'.output.f32')
    if not golden.is_file(): raise ValueError('Missing PyTorch golden output')
    metadata={'format':1,'kind':'image_rgb','model_sha256':report['tflite_sha256'],
              'golden_file':golden.name,'golden_sha256':sha256(golden),
              'mode_note':report.get('mode','Single RGB image input, float32 NHWC [0,1]')}
    if 'use_xnnpack' in report:metadata['use_xnnpack']=bool(report['use_xnnpack'])
    sidecar=Path(str(model)+'.json')
    sidecar.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    bundle=model.with_suffix('.model.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for p in (model,sidecar,golden): archive.write(p,p.name)
    return bundle

def main():
    parser=argparse.ArgumentParser();parser.add_argument('model',type=Path);args=parser.parse_args()
    model=args.model.resolve()
    report=json.loads(model.with_suffix('.json').read_text(encoding='utf-8'))
    print(package_rgb(model,report))

if __name__=='__main__': main()

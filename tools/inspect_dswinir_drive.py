"""Inspect public Drive folders and fetch one benchmark input/GT pair only."""
from pathlib import Path
import hashlib,importlib,io,json,sys,urllib.request,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.tools/python'))
import gdown,requests
from PIL import Image
module=importlib.import_module('gdown.download_folder')
OUT=ROOT/'artifacts/dswinir-benchmark';OUT.mkdir(parents=True,exist_ok=True)
records=[]

def folder(file_id):
    url='https://drive.google.com/drive/folders/'+file_id
    response=requests.get(url,params={'hl':'en'},timeout=35);response.raise_for_status()
    parent,children=module._parse_google_drive_file(url,response.text)
    items=[{'id':i,'name':n,'mime':t} for i,n,t in children]
    records.append({'url':url,'name':parent.name,'items':items})
    print('Folder',parent.name,[(i['name'],i['mime']) for i in items[:12]],flush=True)
    return items

def main():
    weather=folder('1V6V4jcnyUeUE_iqF0JDbQsT0Fd4Dm-ee')
    test=folder('1PDWggNh8ylevFmrjo-JEvlmqsDlWWvZs')
    rain100=next(i for i in test if i['name'].lower().startswith('rain100l'))
    if 'folder' not in rain100['mime']:raise RuntimeError('Rain100L is an archive; inspect before downloading')
    children=folder(rain100['id'])
    inputs=next(i for i in children if i['name'].lower() in ('input','rain','rainy'))
    targets=next(i for i in children if i['name'].lower() in ('target','norain','gt'))
    input_files=folder(inputs['id']);target_files=folder(targets['id'])
    chosen=sorted(input_files,key=lambda i:i['name'])[0]
    target=next((i for i in target_files if i['name']==chosen['name']),None)
    if target is None:
        target=next(i for i in target_files if i['name'].replace('norain','rain')==chosen['name'])
    downloaded={}
    for label,item in [('input',chosen),('target',target)]:
        path=OUT/(label+'.png')
        if not path.exists():gdown.download(id=item['id'],output=str(path),quiet=True,use_cookies=False)
        pixels=Image.open(path).convert('RGB')
        downloaded[label]={'source':'https://drive.google.com/file/d/'+item['id']+'/view','filename':item['name'],'path':path.relative_to(ROOT).as_posix(),'size':list(pixels.size),'pixel_sha256':hashlib.sha256(pixels.tobytes()).hexdigest()}
    archive_info=json.loads((ROOT/'artifacts/dswinir-results-index.json').read_text())
    matches=[]
    with zipfile.ZipFile(archive_info['local_archive']) as archive:
        for name in archive.namelist():
            if not name.endswith('_gt.png'):continue
            pixels=Image.open(io.BytesIO(archive.read(name))).convert('RGB')
            if hashlib.sha256(pixels.tobytes()).hexdigest()==downloaded['target']['pixel_sha256']:
                result_name=name.replace('_gt.png','.png');(OUT/'author-output.png').write_bytes(archive.read(result_name))
                matches.append(result_name)
    report={'folders':records,'benchmark_pair':downloaded,'author_result_matches':matches,'author_results_source':archive_info['source']}
    (ROOT/'research/upstream/dswinir-drive-inspection.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Matched author result:',matches,flush=True)

if __name__=='__main__':main()

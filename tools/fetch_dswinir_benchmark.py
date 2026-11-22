"""Fetch the original-size Rain100L pair matching DSwinIR's published result."""
import hashlib,io,json,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import gdown
from PIL import Image
OUT=ROOT/'artifacts/dswinir-benchmark';OUT.mkdir(parents=True,exist_ok=True)

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    item={'id':'1-3Y7TLZ5EpYYZmFLkRKjV508kcBeibjU','name':'Rain100L.zip'}
    directory=Path(tempfile.gettempdir())/'project3-dswinir-recheck';directory.mkdir(exist_ok=True)
    archive_path=directory/'original-rain100l.zip'
    if not archive_path.exists():gdown.download(id=item['id'],output=str(archive_path),quiet=True,use_cookies=False)
    results_path=directory/'official-rain100l-results.zip'
    result_id='1jCBqB3C32OfqyOyfUYYAd7asUisfl_Ox'
    if not results_path.exists():gdown.download(id=result_id,output=str(results_path),quiet=True,use_cookies=False)
    if digest(archive_path)!='0469017a062bc07efe9ef38f5d93220304dcd463aaddd1b0a21e2d6833327866':raise RuntimeError('Dataset archive changed; review provenance before updating the hash')
    if digest(results_path)!='a06cbe93a48b133b074b651325e230f8d4acb441070636f092b501c7d1f84bc9':raise RuntimeError('Author results archive changed')
    with zipfile.ZipFile(results_path) as archive:
        reference_name='Rain100L/rain-001_gt.png'
        reference=Image.open(io.BytesIO(archive.read(reference_name))).convert('RGB')
        (OUT/'author-groundtruth.png').write_bytes(archive.read(reference_name))
        (OUT/'author-output.png').write_bytes(archive.read('Rain100L/rain-001.png'))
    reference_hash=hashlib.sha256(reference.tobytes()).hexdigest()
    with zipfile.ZipFile(archive_path) as archive:
        candidates=[x for x in archive.namelist() if x.lower().endswith('.png') and any(t in x.lower() for t in ('norain','gt','target'))]
        match=None
        for name in candidates:
            image=Image.open(io.BytesIO(archive.read(name))).convert('RGB')
            if hashlib.sha256(image.tobytes()).hexdigest()==reference_hash:match=name;break
        if match is None:raise RuntimeError('Original dataset GT does not match published DSwinIR GT')
        rain='Rain100L/rainy/rain-001.png'
        if match!='Rain100L/norain-001.png' or rain not in archive.namelist():raise RuntimeError('Unexpected benchmark pair layout')
        (OUT/'original-target.png').write_bytes(archive.read(match))
        (OUT/'original-input.png').write_bytes(archive.read(rain))
        record={'dataset_source':'https://drive.google.com/file/d/'+item['id']+'/view',
                'dataset_link_from_official_dswinir_readme':True,'archive_sha256':digest(archive_path),
                'input_archive_name':rain,'target_archive_name':match,'input_sha256':digest(OUT/'original-input.png'),
                'target_pixel_sha256':reference_hash,'target_matches_published_author_gt_exactly':True,
                'size':list(reference.size),'author_output_archive_name':'Rain100L/rain-001.png',
                'author_results_source':'https://drive.google.com/file/d/'+result_id+'/view','author_results_archive_sha256':digest(results_path)}
    (ROOT/'research/upstream/dswinir-author-benchmark-pair.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Exact original author benchmark pair ready:',record,flush=True)

if __name__=='__main__':main()

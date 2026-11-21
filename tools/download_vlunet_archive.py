"""Download the author-linked VLU-Net archive into Windows temp, outside small D:."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.tools/python'))
import gdown

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--remove-archive',action='store_true',help='Remove only the verified task archive after extracting/hashing both required files')
    args=parser.parse_args()
    directory = Path(tempfile.gettempdir())/'project3-vlunet-weights'
    directory.mkdir(parents=True,exist_ok=True)
    archive = directory/'vlunet_pretrained.7z'
    if not archive.exists():
        partial = sum(p.stat().st_size for p in directory.glob('vlunet_pretrained.7z*.part'))
        required = max(0,6_550_000_000-partial)+2*1024**3
        if shutil.disk_usage(directory).free < required:
            raise RuntimeError('Not enough space for archive plus 2 GiB reserve in temp')
        print('Downloading author archive to',archive,flush=True)
        result = gdown.download(id='1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P',output=str(archive),quiet=True,use_cookies=False,resume=True)
        if not result: raise RuntimeError('Google Drive returned no archive')
    with archive.open('rb') as stream:
        if stream.read(6)!=b"7z\xbc\xaf\x27\x1c": raise RuntimeError('Not a 7z archive')
        stream.seek(0)
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!='921d99d786b6a71449712370dc30386db69495c0fe94bd37fe316efcbc23c077':
        raise RuntimeError('Author archive changed; review before extracting')
    executable = ROOT/'.tools/7zr.exe'
    if not executable.exists(): urllib.request.urlretrieve('https://www.7-zip.org/a/7zr.exe',executable)
    listing = subprocess.run([str(executable),'l','-slt',str(archive)],capture_output=True,check=True)
    (ROOT/'artifacts/vlunet-archive-index.txt').write_bytes(listing.stdout)
    record={'source':'https://drive.google.com/file/d/1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P/view','archive_path':str(archive),'bytes':archive.stat().st_size,'sha256':digest,'extractor_source':'https://www.7-zip.org/a/7zr.exe'}
    (ROOT/'artifacts/vlunet-archive-location.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)
    destination=ROOT/'models/VLU-Net'
    destination.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(destination).free<1_600_000_000: raise RuntimeError('Need at least 1.6 GB free for selected checkpoints')
    subprocess.run([str(executable),'x',str(archive),'-o'+str(destination),
                    r'pretrained_ckpt\5task_vlunet.ckpt',r'pretrained_ckpt\clip_tuned.pth','-y'],check=True)
    expected={'5task_vlunet.ckpt':'ee5dce278d1e5ca7a69a300b5258f919de77555e478cc28bb2cebeb78d17e3f3',
              'clip_tuned.pth':'4e34bdbe20964d04c8e0b80e597828c291a058c80602d30c81152c001c21c6a2'}
    files=[]
    for name,wanted in expected.items():
        path=destination/'pretrained_ckpt'/name
        with path.open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=wanted: raise RuntimeError('Extracted checkpoint hash mismatch: '+name)
        files.append({'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':actual})
    provenance={'status':'downloaded_and_extracted','source':record['source'],
                'archive_bytes':record['bytes'],'archive_sha256':digest,'files':files}
    (ROOT/'research/upstream/vlunet-checkpoint.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    if args.remove_archive:
        if archive.resolve().parent!=directory.resolve() or archive.name!='vlunet_pretrained.7z': raise RuntimeError('Unexpected cleanup path')
        archive.unlink()
    print('Both selected VLU-Net checkpoint hashes verified.',flush=True)

if __name__=='__main__': main()

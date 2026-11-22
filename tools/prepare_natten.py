"""Fetch the exact official NATTEN CPU reference version cited by DSwinIR's author."""
import hashlib,io,json,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
COMMIT='15db9310c28932c8d39e92193fd155a338190f4f'

def main():
    url=f'https://api.github.com/repos/SHI-Labs/NATTEN/tarball/{COMMIT}'
    destination=ROOT/'third_party/NATTEN';destination.mkdir(parents=True,exist_ok=True)
    request=urllib.request.Request(url,headers={'User-Agent':'ProjectIII-conversion'})
    with urllib.request.urlopen(request,timeout=90) as response:data=response.read()
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        for item in archive.getmembers():
            pieces=Path(item.name).parts[1:]
            if not pieces or item.isdir():continue
            if not item.isfile() or any(p in ('..','') for p in pieces):raise RuntimeError('Unsafe source archive member')
            path=destination.joinpath(*pieces)
            if not path.resolve().is_relative_to(destination.resolve()):raise RuntimeError('Archive path escaped destination')
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(item) as stream:path.write_bytes(stream.read())
    record={'repository':'SHI-Labs/NATTEN','tag':'v0.17.1','commit':COMMIT,'source_url':url,'archive_sha256':hashlib.sha256(data).hexdigest(),
            'purpose':'Build official CPU kernels as PyTorch reference; not a mobile dummy or replacement attention',
            'author_environment_confirmation':'https://github.com/Aitical/DSwinIR/issues/6'}
    (ROOT/'research/upstream/natten-source-lock.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Official NATTEN 0.17.1 source ready.',flush=True)

if __name__=='__main__':main()

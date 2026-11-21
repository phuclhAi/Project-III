"""Fetch OpenAI's official CLIP source and SHA256-verified ViT-B/32 weights."""
from pathlib import Path
import ast
import hashlib
import io
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def get(url):
    request = urllib.request.Request(url, headers={'User-Agent':'ProjectIII-model-export'})
    return urllib.request.urlopen(request, timeout=120)

def main():
    lock_file = ROOT/'research/upstream/clip-source-lock.json'
    if lock_file.exists():
        commit = json.loads(lock_file.read_text())['commit']
    else:
        with get('https://api.github.com/repos/openai/CLIP/commits/main') as response:
            commit = json.load(response)['sha']
    source = ROOT/'third_party/CLIP'
    source.mkdir(parents=True,exist_ok=True)
    with get(f'https://codeload.github.com/openai/CLIP/zip/{commit}') as response:
        raw = response.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            parts = Path(entry.filename).parts[1:]
            if not parts: continue
            out = (source/Path(*parts)).resolve()
            if not out.is_relative_to(source.resolve()): raise ValueError('Unsafe archive path')
            if entry.is_dir(): out.mkdir(parents=True,exist_ok=True)
            else:
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_bytes(archive.read(entry))
    code = ast.parse((source/'clip/clip.py').read_text(encoding='utf-8'))
    models = next(ast.literal_eval(n.value) for n in code.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_MODELS' for t in n.targets))
    url = models['ViT-B/32']
    expected = url.split('/')[-2]
    out = ROOT/'models/CLIP/ViT-B-32.pt'
    out.parent.mkdir(parents=True,exist_ok=True)
    if not out.exists():
        print('Downloading official CLIP ViT-B/32 weights…',flush=True)
        temporary = out.with_suffix('.part')
        with get(url) as response, temporary.open('wb') as stream:
            while data := response.read(1024*1024): stream.write(data)
        with temporary.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if digest != expected: raise RuntimeError('CLIP checkpoint checksum mismatch')
        temporary.replace(out)
    with out.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
    if digest != expected: raise RuntimeError('CLIP checkpoint checksum mismatch')
    record = {'repo':'openai/CLIP','commit':commit,'model':'ViT-B/32','model_url':url,'checkpoint':out.relative_to(ROOT).as_posix(),'sha256':digest,'bytes':out.stat().st_size}
    lock_file.parent.mkdir(parents=True,exist_ok=True)
    lock_file.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)

if __name__=='__main__': main()

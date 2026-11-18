import concurrent.futures, json, urllib.request, zipfile, io
from pathlib import Path
import argparse
ROOT = Path(__file__).resolve().parents[1]
REPOS = {
 'Cat-AIR': 'kongwanbianjinyu/Cat-AIR', 'DSwinIR': 'Aitical/DSwinIR',
 'AnyIR': 'Amazingren/AnyIR', 'MIRAGE': 'Amazingren/MIRAGE',
 'BaryIR': 'xl-tang3/BaryIR', 'VLU-Net': 'xianggkl/VLU-Net',
 'DFPIR': 'TxpHome/DFPIR', 'CyclicPrompt': 'RongxinL/CyclicPrompt'
}
def fetch(item, locked=None):
    name, repo = item
    def get(url):
        req = urllib.request.Request(url, headers={'User-Agent':'ImageRestorationResearch/1.0'})
        return urllib.request.urlopen(req,timeout=90).read()
    if locked:
        branch, commit = locked['branch'], locked['commit']
        license_info = locked.get('license')
    else:
        meta = json.loads(get('https://api.github.com/repos/'+repo))
        branch = meta['default_branch']
        commit = json.loads(get(f'https://api.github.com/repos/{repo}/commits/{branch}'))['sha']
        license_info = meta.get('license')
    raw = get(f'https://codeload.github.com/{repo}/zip/{commit}')
    target = (ROOT/'third_party'/name).resolve()
    target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for entry in z.infolist():
            relative = Path(*Path(entry.filename).parts[1:])
            if not relative.parts: continue
            dest = (target/relative).resolve()
            if not dest.is_relative_to(target): raise ValueError('Unsafe archive path')
            if entry.is_dir(): dest.mkdir(parents=True,exist_ok=True)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(z.read(entry))
        files=[str(Path(*Path(e.filename).parts[1:])).replace('\\','/') for e in z.infolist() if not e.is_dir() and e.filename.lower().endswith(('.pth','.pt','.ckpt','.onnx','.tflite','.md'))]
    result = {'name':name,'repo':repo,'commit':commit,'branch':branch,'source_bytes':len(raw),
      'license':license_info, 'files':files}
    print(json.dumps(result,ensure_ascii=True),flush=True)
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=list(REPOS), default=list(REPOS))
    parser.add_argument('--refresh-lock',action='store_true',help='Resolve current upstream commits instead of restoring the recorded ones')
    args=parser.parse_args()
    lock_path=ROOT/'research/source-lock.json'
    existing=json.loads(lock_path.read_text(encoding='utf-8')) if lock_path.exists() else []
    locked={row['name']:row for row in existing if row.get('commit')}
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(fetch,(name,REPOS[name]),None if args.refresh_lock else locked.get(name)):name for name in args.models}
        for f in concurrent.futures.as_completed(futures):
            try: results.append(f.result())
            except Exception as e:
                row={'name':futures[f],'error':str(e)}
                results.append(row)
                print(json.dumps(row),flush=True)
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    (ROOT/'research/source-fetch-results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    if args.refresh_lock or not lock_path.exists():
        for row in results:
            if row.get('commit'): locked[row['name']]=row
        lock_path.write_text(json.dumps(list(locked.values()),indent=2),encoding='utf-8')
    if any('error' in row for row in results): raise SystemExit(1)

if __name__=='__main__':
    main()

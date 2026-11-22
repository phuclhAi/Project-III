"""Look for moved releases/configs in the small official fork networks."""
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def gh(endpoint,*args):
    p=subprocess.run(['gh','api',endpoint,*args],capture_output=True,timeout=50)
    try:return json.loads(p.stdout)
    except Exception:return {'error':p.stderr.decode(errors='replace')[:500]}
def fork_info(item):
    repo=item['full_name'];tree=gh(f'repos/{repo}/git/trees/{item["default_branch"]}?recursive=1')
    candidates=[{'path':f['path'],'bytes':f.get('size')} for f in tree.get('tree',[]) if f['type']=='blob' and f['path'].lower().endswith(('.pth','.pt','.ckpt','.safetensors','.yaml','.yml'))]
    return {'repository':repo,'parent':item['parent_repo'],'pushed_at':item['pushed_at'],'candidate_files':candidates}
def main():
    parents=['Amazingren/AnyIR','RongxinL/CyclicPrompt','Aitical/DSwinIR','MingC715/D3Net']
    forks=[];summary=[]
    for parent in parents:
        items=gh('repos/'+parent+'/forks?per_page=100&sort=newest')
        if not isinstance(items,list):summary.append({'repository':parent,'error':items});continue
        summary.append({'repository':parent,'public_fork_count':len(items)})
        for item in items:item['parent_repo']=parent;forks.append(item)
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fork_info,forks[:40]))
    queries=['"RamIR" "Mamba" language:Python','"class RamIR" language:Python','"Dynamic Degradation Decomposition" in:readme']
    searches=[]
    for q in queries:
        endpoint='search/repositories' if 'in:readme' in q else 'search/code'
        result=gh(endpoint,'--method','GET','-f','q='+q,'-f','per_page=30')
        searches.append({'query':q,'total_count':result.get('total_count'),'items':[{'repository':x.get('repository',{}).get('full_name',x.get('full_name')),'path':x.get('path'),'url':x.get('html_url')} for x in result.get('items',[])]})
    record={'checked_on':'2026-11-21','repositories':summary,'forks':results,'searches':searches,'note':'Fork candidates are not automatically official checkpoints; provenance and configuration still require verification.'}
    path=ROOT/'research/upstream/remaining-fork-check-20261121.json';path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)
if __name__=='__main__':main()

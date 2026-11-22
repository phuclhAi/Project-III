"""Audit official resource links without mistaking previews/results for weights."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import base64,datetime,hashlib,json,re,subprocess,time,urllib.request,urllib.error

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/remaining-recheck';OUT.mkdir(parents=True,exist_ok=True)
REPOS={'AnyIR':'Amazingren/AnyIR','CyclicPrompt':'RongxinL/CyclicPrompt','DSwinIR':'Aitical/DSwinIR','Cat-AIR':'kongwanbianjinyu/Cat-AIR','D3Net-candidate':'MingC715/D3Net','D3Net-readme-origin':'Anonymous0515/D3Net'}

def gh(endpoint):
    r=subprocess.run(['gh','api',endpoint],capture_output=True,timeout=50)
    try:data=json.loads(r.stdout)
    except Exception:data={'error':r.stderr.decode(errors='replace')[:1000]}
    return r.returncode,data

def http(url):
    started=time.monotonic()
    row={'url':url}
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'ProjectIII-resource-audit/1.0','Range':'bytes=0-65535'})
        with urllib.request.urlopen(req,timeout=25) as response:
            data=response.read(65536)
            row.update(status=response.status,final_url=response.url,content_type=response.headers.get('Content-Type'),content_disposition=response.headers.get('Content-Disposition'),content_length=response.headers.get('Content-Length'))
        if 'html' in (row['content_type'] or '').lower():
            text=data.decode('utf-8',errors='replace')
            title=re.search(r'<title[^>]*>(.*?)</title>',text,re.S|re.I)
            row['title']=re.sub(r'\s+',' ',title[1]).strip() if title else None
            row['response_contains_checkpoint_bytes']=False
        else:row['response_contains_checkpoint_bytes']=bool(re.search(r'\.(pth|pt|ckpt)(?:\b|[";])',row.get('content_disposition') or url,re.I))
    except urllib.error.HTTPError as e:row.update(status=e.code,error=str(e))
    except Exception as e:row.update(status=None,error=type(e).__name__+': '+str(e)[:700])
    row['elapsed_seconds']=round(time.monotonic()-started,2)
    return row

def repo_record(item):
    name,repo=item
    rc,meta=gh('repos/'+repo)
    record={'model':name,'repository':repo,'metadata_http_ok':rc==0}
    if rc:return record|{'error':meta}
    branch=meta['default_branch']
    record.update(default_branch=branch,pushed_at=meta['pushed_at'],created_at=meta['created_at'],description=meta['description'])
    _,tree=gh(f'repos/{repo}/git/trees/{branch}?recursive=1')
    record['commit']=tree.get('sha')
    record['files']=[{'path':f['path'],'bytes':f.get('size')} for f in tree.get('tree',[]) if f['type']=='blob']
    _,readme=gh('repos/'+repo+'/readme')
    body=base64.b64decode(readme.get('content','')).decode('utf-8',errors='replace')
    (OUT/(name+'-README.md')).write_text(body,encoding='utf-8')
    record['readme_sha256']=hashlib.sha256(body.encode()).hexdigest()
    record['readme_urls']=sorted(set(re.findall(r'https?://[^\s<>"\)]+',body)))
    _,releases=gh('repos/'+repo+'/releases?per_page=100')
    record['releases']=[{'tag':r['tag_name'],'assets':[{'name':a['name'],'bytes':a['size'],'url':a['browser_download_url']} for a in r['assets']]} for r in releases] if isinstance(releases,list) else releases
    _,issues=gh('repos/'+repo+'/issues?state=all&per_page=100')
    relevant=[]
    if isinstance(issues,list):
        for issue in issues:
            if 'pull_request' in issue:continue
            if not re.search('weight|checkpoint|pretrain|release|model|link|missing|权重|模型|代码',issue['title'],re.I):continue
            _,comments=gh(f'repos/{repo}/issues/{issue["number"]}/comments?per_page=100')
            relevant.append({'number':issue['number'],'title':issue['title'],'url':issue['html_url'],'body':issue.get('body'),'comments':[{'author':c['user']['login'],'body':c['body'],'url':c['html_url']} for c in comments] if isinstance(comments,list) else comments})
    record['relevant_issues']=relevant
    print('Repository checked:',name,'commit',record['commit'],flush=True)
    return record

def main():
    report={'checked_at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(),'repositories':[],'http_links':[],'huggingface_searches':[]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(repo_record,item) for item in REPOS.items()]):
            report['repositories'].append(future.result())
    urls={
      'https://link.springer.com/article/10.1007/s10489-024-06226-y',
      'https://arxiv.org/abs/2502.19068',
      'https://kongwanbianjinyu.github.io/Cat-AIR/',
      'https://huggingface.co/api/collections/jiachenjiang/cat-air-6703f63c41373954c1f36aa0',
      'https://huggingface.co/api/spaces/jiachenjiang/Cat-AIR',
      'https://huggingface.co/api/models?author=jiachenjiang',
      'https://drive.google.com/file/d/1S7RLqnwhNG1cdwvDmAyrsbWaQ1F57XOg/view',
      'https://drive.usercontent.google.com/download?id=1S7RLqnwhNG1cdwvDmAyrsbWaQ1F57XOg&export=download&confirm=t',
      'https://drive.google.com/file/d/1yQcnuRUepg9NW5DVh3MmBFlA-H1r7y7E/view'}
    for repo in report['repositories']:
        for url in repo.get('readme_urls',[]):
            if any(s in url for s in ('drive.google.com','huggingface.co','pan.baidu.com')):urls.add(url)
        for issue in repo.get('relevant_issues',[]):
            for text in [issue.get('body') or '',*[c.get('body','') for c in issue.get('comments',[])]]:
                for url in re.findall(r'https?://[^\s<>"\)]+',text):
                    if any(s in url for s in ('drive.google.com','pan.baidu.com')):urls.add(url)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for future in as_completed([pool.submit(http,url) for url in sorted(urls)]):report['http_links'].append(future.result())
    for name in ['RamIR','D3Net','DSwinIR','AnyIR','CyclicPrompt','Cat-AIR','CART']:
        for kind in ('models','spaces'):
            url=f'https://huggingface.co/api/{kind}?search={name}&limit=100'
            try:
                with urllib.request.urlopen(url,timeout=25) as r:items=json.load(r)
                ids=[x.get('id') for x in items]
                report['huggingface_searches'].append({'query':name,'kind':kind,'ids':ids})
            except Exception as e:report['huggingface_searches'].append({'query':name,'kind':kind,'error':str(e)})
    # Keep reproducible metadata and links, without copying entire issue threads.
    for repo in report['repositories']:
        for issue in repo.get('relevant_issues',[]):
            for item in [issue,*issue.get('comments',[])]:
                body=item.pop('body',None) or ''
                item['body_sha256']=hashlib.sha256(body.encode()).hexdigest()
                item['body_characters']=len(body)
    report['http_note']='An HTML preview is not checkpoint bytes. A 200 preview can describe a real downloadable file; filenames, archive contents and complete-download hashes are verified separately.'
    path=ROOT/'research/upstream/remaining-links-recheck-20261121.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Audit saved:',path,flush=True)

if __name__=='__main__':main()

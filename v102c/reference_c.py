"""Fetch only the public machine-readable reference tables, never use them for fitting."""
from core_c import *
import requests
def get(job):
    paper,tag,k=job
    name='apj'+tag+'t'+str(k)+'_mrt.txt'
    f=S/name
    if f.exists():return
    for revision in ['revision1','revision2','revision3']:
        url=f'https://content.cld.iop.org/journals/0004-637X/{paper}/{revision}/{name}'
        try:
            r=requests.get(url,timeout=(15,40))
            if r.ok and 'ZTF18' in r.text and 'Bytes' in r.text:
                f.write_bytes(r.content)
                f.with_suffix('.json').write_text(json.dumps(dict(url=url,sha256=B.sha(f))))
                print(name,len(r.content),r.text[:140],flush=True);return
        except requests.RequestException as e:print(str(e)[-80:])
    print('Missing',name,flush=True)
if __name__=='__main__':
    jobs=[('902/1/47','abb13b',3),('886/2/152','ab4cf5',3)]
    with ThreadPoolExecutor(2) as pool:list(pool.map(get,jobs))

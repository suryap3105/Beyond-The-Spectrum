import requests,gzip,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def fetch(repo):
 try:
  r=requests.get('https://api.github.com/repos/'+repo+'/git/trees/HEAD?recursive=1',timeout=50)
  r.raise_for_status()
  d=r.json()
  dest=Path('sources')/(repo.split('/')[1]+'.json.gz');dest.parent.mkdir(exist_ok=True);dest.write_bytes(gzip.compress(r.content,mtime=0))
  print(repo,len(d['tree']),d['truncated'],[a['path'] for a in d['tree'] if 'spec' in a['path']][:4],[a['path'] for a in d['tree']][:9])
 except Exception as e:print(str(e)[:132])
with ThreadPoolExecutor(2) as ex:
 list(ex.map(fetch,['astrocatalogs/sne-2015-2019','astrocatalogs/sne-2020-2024']))

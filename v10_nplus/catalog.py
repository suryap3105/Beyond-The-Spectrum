import requests,json,gzip,io
from pathlib import Path
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
s=D/'sources'
def match():
 h=pd.read_csv(D.parent/'v10_m/results/events.csv',index_col='oid')
 matches=[]
 for f in s.glob('sne*.json.gz'):
  raw=json.loads(gzip.decompress(f.read_bytes()))
  names={v['path'].split('.')[0].lower():v for v in raw['tree']}
  for oid,row in h.iterrows():
   k='sn'+row.parent.lower()
   if k in names:
    v=names[k];matches.append(dict(oid=oid,subtype=row.subtype,pr=row.p_Ia,name=row.parent,sz=v['size'],path=v['path'],repo=f.name.split('.')[0],sha=raw['sha']))
 return pd.DataFrame(matches)
def fetch(row):
 f=s/'osc'/(row.oid+'.json.gz');f.parent.mkdir(exist_ok=True)
 if not f.exists():
  url='https://raw.githubusercontent.com/astrocatalogs/'+row.repo+'/'+row.sha+'/'+row.path
  try:
   r=requests.get(url,timeout=30);r.raise_for_status()
   b=r.content if not row.path.endswith('.gz') else gzip.decompress(r.content)
   json.loads(b);f.write_bytes(gzip.compress(b,mtime=0))
  except Exception as e:print(str(e)[:60]);return
 rec=next(iter(json.loads(gzip.decompress(f.read_bytes())).values()))
 if rec.get('spectra'):print(row.oid,row.name,row.subtype,len(rec['spectra']),list(rec['spectra'][0])[:12])
if __name__=='__main__':
 a=match()
 with ThreadPoolExecutor(3) as ex:list(ex.map(fetch,a[a.sz>9500].itertuples()))

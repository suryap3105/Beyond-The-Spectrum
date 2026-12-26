from dr2 import s
from concurrent.futures import ThreadPoolExecutor
import gzip,requests,time,re,pandas as pd
def pool():
 h=pd.read_csv(s.parents[1]/'v10_m/results/events.csv',index_col='oid')
 extras=pd.read_csv(s.parents[1]/'v10_n/results/union_additions.csv').query("model=='full_fusion'").oid
 a=pd.read_csv(s/'spec_index.csv').dropna(subset=['phase']).sort_values('phase',key=lambda x:abs(x))
 a=a[a.ztfname.isin(h.index)].drop_duplicates('ztfname').set_index('ztfname')
 a['H_Ia']=h.p_Ia
 a['bin']=pd.cut(a.H_Ia.fillna(-1),[-2,-.1,.25,.5,.75,.9,1],include_lowest=True).astype(str)
 a['audit']=a.index.isin(extras)
 a=a.sample(frac=1,random_state=1739)
 keep=a.groupby('bin').cumcount()<35
 a['stratified_pilot']=keep|a.audit
 a['requested']=True
 return a
def fetch(f):
 assert re.fullmatch('ZTF[0-9a-z]+_[0-9]{8}_[a-zA-Z0-9.+_-]+[.]ascii',f)
 p=s/'dr2'/(f+'.gz')
 if p.exists():return True
 for _ in range(2):
  try:
   r=requests.get('https://ztfcosmo.in2p3.fr/download/spectra__'+f,timeout=(15,40))
   if r.status_code==429:time.sleep(45);continue
   r.raise_for_status()
   assert b'<html' not in r.content[:220] and len(r.content)>1200
   p.write_bytes(gzip.compress(r.content,mtime=0));time.sleep(.8)
   return True
  except Exception as e:print(f,str(e)[:60],flush=True);time.sleep(1)
 return False
if __name__=='__main__':
 (s/'dr2').mkdir(exist_ok=True)
 a=pool();print(a.groupby('bin').requested.agg(['sum','size']),a.audit.sum())
 a.to_csv(s/'sampling.csv')
 files=a[a.requested].sort_values('audit',ascending=False).basename.tolist()
 with ThreadPoolExecutor(3) as ex:
  if sum(ex.map(fetch,files[:5])):print('got',sum(ex.map(fetch,files[5:])))

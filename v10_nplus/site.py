from pathlib import Path
import pandas as pd
import requests,io,time,gzip,hashlib
from astropy.io import fits
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
def sample():
 p=pd.read_csv(D.parent/'v10_m/results/events.csv',usecols=['oid']).oid
 h=pd.read_csv(D.parent/'v101s/results/joint_parents.csv',index_col='object_id',low_memory=False).loc[p]
 g=pd.read_csv(D.parent/'v10_n/results/hosts.csv',index_col='object_id').loc[p]
 # Observations after DR9 imaging. Sample by deterministic shuffle, with no scores or truth in selection.
 a=h[g.active & (h.trigger>=59215)].sample(frac=1,random_state=1739)
 return a
def site(arg):
 oid,a=arg
 p=D/'sources/site'/(oid+'.fits.gz');p.parent.mkdir(exist_ok=True)
 if p.exists():return True
 try:
  r=requests.get('https://www.legacysurvey.org/viewer/fits-cutout',params={'ra':round(a.ra,7),'dec':round(a.dec,7),
    'layer':'ls-dr9','bands':'grz','size':48,'pixscale':.262,'invvar':1},timeout=(12,35))
  if r.status_code==429:time.sleep(60);return False
  r.raise_for_status()
  with fits.open(io.BytesIO(r.content)) as f:
   if f[0].data.shape!=(3,48,48):return False
  p.write_bytes(gzip.compress(r.content,mtime=0));time.sleep(.7);return True
 except Exception as e:print(str(e)[:88],flush=True);return False
if __name__=='__main__':
 a=sample();print('Eligible',len(a))
 with ThreadPoolExecutor(3) as ex:
  n=sum(ex.map(site,a.iloc[:6].iterrows()));print('Pilot',n)
  if n>=2:print('Remaining',sum(ex.map(site,a.iloc[6:].iterrows())))

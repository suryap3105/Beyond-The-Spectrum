from registry import *
from concurrent.futures import ThreadPoolExecutor
import requests,time
def fetch(o):
 p=S/'dr2phot'/(o+'.csv.gz')
 if p.exists():return True
 for t in range(2):
  try:
   r=requests.get('https://ztfcosmo.in2p3.fr/download/lightcurves__'+o+'_lc.csv',timeout=(12,35))
   r.raise_for_status()
   if 'mjd' not in r.text[:500]:print(r.text[:115]);return False
   p.write_bytes(gzip.compress(r.content,mtime=0))
   time.sleep(.6);return True
  except Exception as e:print(str(e)[:73]);time.sleep(1)
 return False
if __name__=='__main__':
 (S/'dr2phot').mkdir(exist_ok=True)
 ids=table(S/'challenge.csv').index
 if fetch(ids[0]):
  print(pd.read_csv(S/'dr2phot'/(ids[0]+'.csv.gz'),nrows=1).to_string(index=False))
  with ThreadPoolExecutor(3) as ex:print('got',sum(ex.map(fetch,ids)))

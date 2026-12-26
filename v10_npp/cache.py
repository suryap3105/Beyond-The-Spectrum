from public import *
import time,csv,sys,re
def fetch(oid):
 assert re.fullmatch(r'ZTF[0-9]{2}[a-z]{7}',oid)
 p=S/'broker'/(oid+'.json.gz')
 if p.exists():return True
 for i in range(3):
  try:
   r=requests.get('https://api.alerce.online/ztf/v1/objects/'+oid+'/lightcurve',timeout=(12,48))
   if r.status_code==429:time.sleep(max(30,int(r.headers.get('Retry-After',30))));continue
   if r.status_code==404:return False
   r.raise_for_status()
   assert 'detections' in r.json()
   p.write_bytes(gzip.compress(r.content,mtime=0))
   time.sleep(.65);return True
  except Exception as e:
   time.sleep(2)
 return False
def batch(ids):
 (S/'broker').mkdir(exist_ok=True)
 with ThreadPoolExecutor(3) as ex:print('retrieved',sum(ex.map(fetch,ids)),len(ids))
if __name__=='__main__':
 if 'validation' in sys.argv:ids=[r['oid'] for r in csv.DictReader((S/'external.csv').open())]
 else:ids=[r['oid'] for r in csv.DictReader((D.parent/'v10_nplus/results/remaining45.csv').open()) if r['priority'] in ('repeat paired g/r','constrain phase')]
 batch(ids)

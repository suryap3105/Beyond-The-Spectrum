"""Fill missing 2024 curves via the public ALeRCE light-curve service."""
from auto_data import *
from extend_fetch import DETECT
import requests,time
def get(oid):
    path=OUT/'rest'/f'{oid}.json'
    if path.exists():return
    for i in range(2):
        try:
            r=requests.get('https://api.alerce.online/ztf/v1/objects/'+oid+'/lightcurve',timeout=(8,18))
            if r.status_code==404:rows=[]
            else:
                r.raise_for_status()
                rows=r.json().get('detections',[])
            out=[]
            for row in rows:
                assert row.get('oid',oid)==oid
                if 60250<=row['mjd']<60766:
                    out.append({k:row.get(k) for k in DETECT.split(',')})
                    out[-1]['oid']=oid
            path.write_text(json.dumps(out))
            time.sleep(.25)
            return
        except requests.RequestException as e:
            if i:print('missing',oid,str(e)[:50],flush=True)
            time.sleep(2)
def run():
    (OUT/'rest').mkdir(exist_ok=True)
    p=pd.read_csv(OUT/'pool.csv')
    successful=set()
    for path in (OUT/'alert').glob('*.csv.gz'):
        successful.update(pd.read_csv(path,usecols=['i:objectId'])['i:objectId'])
    if (OUT/'fallback.parquet').exists():
        successful.update(pd.read_parquet(OUT/'fallback.parquet').oid)
    need=sorted(set(p.oid)-successful)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0,len(need),24):
            list(pool.map(get,need[i:i+24]))
            found=[k for k in need[:i+24] if (OUT/'rest'/f'{k}.json').exists()]
            print('objects',len(found),'with rows',sum((OUT/'rest'/f'{k}.json').stat().st_size>2 for k in found),flush=True)
            if not found:break
if __name__=='__main__':run()

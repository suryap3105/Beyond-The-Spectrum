"""Additional pre-2024 BTS peculiar Ia examples. Only public ZTF identifiers go to the broker."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from extend_sample import BASE,sky,cKDTree,angle
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np,requests,json,re,time
PEC=['SN Iax','SN Ia-91bg','SN Ia-pec','SN Ia-CSM','SN Ia-SC']
def pool():
    b=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv')
    b=b[b.type.isin(PEC)&b.IAUID.str.fullmatch('SN20(18|19|20|21|22|23)[a-z]+',na=False)].copy()
    b['oid']=b.ZTFID
    b['parent']=b.IAUID.str[2:]
    b['ra']=b.RA.apply(angle)*15.
    b['dec']=b.Dec.apply(angle)
    b['z']=pd.to_numeric(b.redshift,errors='coerce')
    b['ext0']=b.A_V*3.3/3.1
    b['ext1']=b.A_V*2.29/3.1
    reg=pd.read_csv(BASE/'v10/features/cohort.csv',usecols=['object_id','parent','ra','dec','protected','overlaps_later','ambiguous'])
    reg=reg[reg.protected|reg.overlaps_later|reg.ambiguous].rename(columns={'object_id':'oid'})
    old=pd.concat([reg,pd.read_csv(BASE/'oanet_0.9/results/flow.csv',usecols=['parent','ra','dec'])]+[
        pd.read_csv(ROOT/f'{sub}/objects.csv',usecols=['oid','parent','ra','dec']) for sub in ['early','extended']])
    later=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv',usecols=['ZTFID','IAUID','RA','Dec'])
    later=later[later.ZTFID.isin(pd.read_csv(ROOT/'automatic/pool.csv').oid)].copy()
    later['oid']=later.ZTFID
    later['ra']=later.RA.apply(angle)*15.
    later['dec']=later.Dec.apply(angle)
    old=pd.concat([old,later],ignore_index=True)
    near=cKDTree(sky(old.dropna(subset=['ra','dec']))).query(sky(b))[0]*206264.806
    unique=cKDTree(sky(b)).query(sky(b),k=2)[0][:,1]*206264.806>10
    b=b[unique&(near>10)&~b.oid.isin(old.oid)&~b.parent.isin(old.parent)&b.z.between(.0001,.5)]
    b=b[['parent','oid','z','ext0','ext1','type']].set_index('parent')
    assert b.index.is_unique and b.oid.is_unique
    return b
def grab(oid):
    assert re.fullmatch('ZTF[12][0-9][a-z]{7}',oid)
    path=HERE/'rest'/(oid+'.json')
    if path.exists():return
    for i in range(2):
        try:
            r=requests.get('https://api.alerce.online/ztf/v1/objects/'+oid+'/lightcurve',timeout=(9,28))
            if r.status_code!=404:r.raise_for_status()
            rows=r.json()['detections'] if r.status_code!=404 else []
            out=[]
            for row in rows:
                assert row.get('oid',oid)==oid
                if row['mjd']>=60310:continue
                d={k:row.get(k) for k in ['mjd','fid','magpsf','sigmapsf','isdiffpos','dubious','rb']}
                out.append(dict(d,oid=oid))
            path.write_text(json.dumps(out))
            time.sleep(.25)
            return
        except requests.RequestException as e:
            if i:print(oid,str(e)[:70],flush=True)
            time.sleep(1.2)
if __name__=='__main__':
    b=pool()
    print('training candidates',len(b),b.type.value_counts().to_dict(),flush=True)
    b.to_csv(HERE/'extra.csv')
    (HERE/'rest').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:list(executor.map(grab,sorted(b.oid)))


"""Fill missing public alert histories with catalogue measurements and get signed auxiliary epochs."""
from auto_data import *
import requests,io,time
from extend_fetch import DETECT,FORCE

def collect(ids,forced):
    key='forced' if forced else 'fallback'
    frames=[]
    for i in range(0,len(ids),60):
        keys=ids[i:i+60]
        fields,table=(FORCE,'forced_photometry') if forced else (DETECT,'detection')
        sql=f"SELECT {fields} FROM ztf.{table} WHERE oid IN ("+','.join("'"+k+"'" for k in keys)+") AND fid IN (1,2) AND mjd BETWEEN 60250 AND 60766"
        r=requests.get('https://tap.alerce.online/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=120000,QUERY=sql),timeout=(12,45))
        r.raise_for_status()
        a=pd.read_csv(io.BytesIO(r.content))
        assert len(a)<120000 and set(a.oid)<=set(keys)
        frames.append(a)
        if i==0:print(key,'first batch',len(a),flush=True)
        time.sleep(.35)
    if frames:
        data=pd.concat(frames,ignore_index=True)
        data.to_parquet(OUT/f'{key}.parquet')
        print(key,'objects and observations',data.oid.nunique(),len(data),flush=True)
def run():
    p=pd.read_csv(OUT/'pool.csv')
    covered=set()
    successful=set()
    for path in (OUT/'alert').glob('*.csv.gz'):
        meta=json.loads(path.with_suffix('.json').read_text())
        covered.update(meta['ids'])
        successful.update(pd.read_csv(path,usecols=['i:objectId'])['i:objectId'])
    (OUT/'unavailable.json').write_text(json.dumps(sorted(set(p.oid)-covered)))
    missing=sorted(set(p.oid)-successful)
    print('fallback needed',len(missing),flush=True)
    collect(missing,False)
    collect(sorted(p.oid),True)
if __name__=='__main__':run()

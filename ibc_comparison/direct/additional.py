"""Select another time block without classifications, keeping previously reserved events out."""
from extra import HERE,ROOT,BASE,angle,cKDTree,sky,pd,np,json,time,requests,re
from extend_fetch import DETECT
from extend_photometry import detections
from cohorts import clip
from concurrent.futures import ThreadPoolExecutor
import io,sys,joblib,hashlib
OUT=HERE/'later'
OUT.mkdir(exist_ok=True)
def select():
    b=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv',usecols=['ZTFID','IAUID','RA','Dec','redshift','A_V'])
    b=b[b.IAUID.str.fullmatch('SN2025[a-z]+',na=False)&b.ZTFID.str.fullmatch('ZTF[12][0-9][a-z]{7}',na=False)].copy()
    b['parent']=b.IAUID.str[2:]
    b['oid']=b.ZTFID
    b['ra']=b.RA.map(angle)*15
    b['dec']=b.Dec.map(angle)
    b['ext0']=b.A_V*3.3/3.1
    b['ext1']=b.A_V*2.29/3.1
    z=pd.to_numeric(b.redshift,errors='coerce')
    b['z']=z.where(z.between(.0001,.5))
    source=pd.read_csv(BASE/'v10/features/cohort.csv',usecols=['parent','object_id','ra','dec']).rename(columns={'object_id':'oid'})
    other=pd.read_csv(BASE/'oanet_0.9/results/flow.csv',usecols=['parent','ra','dec'])
    older=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv',usecols=['ZTFID','IAUID','RA','Dec'])
    older=older[older.ZTFID.isin(pd.concat([pd.read_csv(HERE/'extra.csv').oid,pd.read_csv(ROOT/'automatic/pool.csv').oid]))].copy()
    older['ra']=older.RA.map(angle)*15
    older['dec']=older.Dec.map(angle)
    older['parent']=older.IAUID.str[2:]
    older['oid']=older.ZTFID
    used=pd.concat([other,source,older]+[pd.read_csv(ROOT/name/'objects.csv',usecols=['parent','oid','ra','dec']) for name in ['early','extended']],ignore_index=True)
    near=cKDTree(sky(used.dropna(subset=['ra','dec']))).query(sky(b))[0]*206264.806
    ok=(near>10)&~b.parent.isin(used.parent)&~b.oid.isin(used.oid)&~b.oid.duplicated(False)&~b.parent.duplicated(False)&(cKDTree(sky(b)).query(sky(b),k=2)[0][:,1]*206264.806>10)
    p=b.loc[ok,['parent','oid','ext0','ext1','z']].dropna(subset=['ext0','ext1']).set_index('parent')
    print('2025 all, disjoint, known z',len(b),len(p),p.z.notna().sum(),flush=True)
    return p
def fetch(ids):
    assert all(re.fullmatch('ZTF[12][0-9][a-z]{7}',k) for k in ids)
    path=OUT/('batch_'+hashlib.sha256(','.join(ids).encode()).hexdigest()[:16]+'.csv')
    if not path.exists():
        query=f"SELECT {DETECT} FROM ztf.detection WHERE oid IN ("+','.join("'"+k+"'" for k in ids)+") AND fid IN (1,2) AND mjd BETWEEN 60616 AND 61131"
        resp=requests.get('https://tap.alerce.online/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=120000,QUERY=query),timeout=(10,45))
        resp.raise_for_status()
        data=pd.read_csv(io.BytesIO(resp.content))
        assert len(data)<120000 and set(data.oid)<=set(ids)
        path.write_bytes(resp.content)
        time.sleep(.5)
    return pd.read_csv(path)
def collect():
    p=select()
    ids=sorted(p.oid)
    raw=detections(pd.concat([fetch(ids[i:i+50]) for i in range(0,len(ids),50)],ignore_index=True))
    c={}
    p['status']='no detection'
    for k,oid in p.oid.items():
        if oid not in raw:continue
        a=raw[oid]
        a=a[np.lexsort((a[:,3],a[:,0],a[:,1]))]
        a=a[np.r_[True,(np.diff(a[:,1])!=0)|(np.diff(a[:,0])>2/86400)]]
        v=clip(a)
        if v is None:continue
        if not 60676<=v[0,0]<61041:
            p.loc[k,'status']='outside year'
            continue
        c[k]=v
        p.loc[k,'status']='eligible'
    print(p.status.value_counts(),flush=True)
    p.to_csv(OUT/'selection.csv')
    p=p.loc[list(c)].copy()
    p['start']=[a[0,0] for a in c.values()]
    p['n']=[len(a) for a in c.values()]
    print(p.n.describe())
    p.to_parquet(OUT/'info.parquet')
    joblib.dump((c,{}),OUT/'photometry.joblib')
if __name__=='__main__':
    if '--fetch' in sys.argv:collect()
    else:select()


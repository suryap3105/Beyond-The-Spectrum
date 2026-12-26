"""Use only historical episode photometry and explicitly allowed colour/redshift fields."""
import csv
import numpy as np
import pandas as pd
from fit_bank import meta,OUT,CACHE,features,Parallel,delayed,thin
from threadpoolctl import threadpool_limits

DEST=OUT/'precision'
DEST.mkdir(exist_ok=True)

def supplement(p):
    # Read a single measurement by ID from the archived BTS snapshot.
    wanted=set(p.oid)
    with open(OUT.parent/'oanet_0.8/data/raw/BTS.csv',encoding='utf-8-sig') as f:
        rows=csv.DictReader(line for line in f if line.strip())
        red=[(r['ZTFID'],r['redshift']) for r in rows if r['ZTFID'] in wanted]
    z=pd.DataFrame(red,columns=['oid','z']).set_index('oid').z
    assert z.index.is_unique and p.oid.is_unique
    z=pd.to_numeric(p.oid.map(z),errors='coerce')
    return p.z.fillna(z.where(z.between(.0001,.5)))

def context(p):
    data=pd.read_csv(OUT.parent/'v101_102r/sources/context.csv.gz')
    data=data[data.objectId.isin(p.oid)].copy()
    time=data.objectId.map(p.set_index('oid').start)
    data=data[(data.jd-2400000.5-time).between(-30,90)]
    data=data[data.distpsnr1.between(0,4)&data.srmag1.between(10,24)&data.sgmag1.between(10,25)]
    data=data.groupby('objectId')[['sgmag1','srmag1','simag1','distpsnr1']].median()
    host=pd.read_csv(OUT.parent/'v10/inputs/host_associations.csv.gz')
    h=host[host.accepted.eq(True)].set_index('oid')
    a=data.reindex(p.oid)
    a.index=p.index
    out=pd.DataFrame(index=p.index)
    out['gr']=p.oid.map(h.g_r).fillna(a.sgmag1-a.srmag1)
    out['ri']=p.oid.map(h.r_i).fillna(a.srmag1-a.simag1.where(a.simag1.between(10,24)))
    out['r']=p.oid.map(h.r).fillna(a.srmag1)
    out['sep']=p.oid.map(h.separation).fillna(a.distpsnr1)
    print('context',out.count().to_dict(),flush=True)
    return out

def make():
    p,c=meta()
    p=p[p.survey=='ZTF'].copy()
    p['catalog']=supplement(p)
    p.to_csv(DEST/'cohort.csv')
    context(p).to_parquet(DEST/'host.parquet')
    assert p.index.is_unique and (p.loc[p.status=='train','start']+90).max()<p.loc[p.status=='later','start'].min()
    print(p.groupby('status')[['catalog','z']].count(),flush=True)
    with Parallel(n_jobs=4,batch_size=48) as pool:
        for tag,day in [('base',90),('base',30),('base',60),('thin',90)]:
            sel=p[(p.catalog.notna())&p.z.isna()]
            if tag=='thin':
                sel=sel[sel.status=='later']
            def obs(k):
                x=c[k]
                return thin(x,k) if tag=='thin' else x[x[:,0]-x[0,0]<=day]
            data=pool(delayed(features)(obs(k),'ZTF',[r.ext0,r.ext1],r.catalog,27.5) for k,r in sel.iterrows())
            q=pd.DataFrame(data,index=sel.index).filter(regex='^known_')
            assert np.allclose(q.known_salt_z,sel.catalog)
            q.to_parquet(DEST/f'z_{day}_{tag}.parquet')
            print(tag,day,len(q),flush=True)

def bank(ids,day=90,tag='base',more=True):
    d=pd.read_parquet(CACHE/f'{day}_{tag}.parquet').loc[ids].copy()
    if more:
        d.update(pd.read_parquet(DEST/f'z_{day}_{tag}.parquet'),overwrite=False)
    return d

def thin_prefixes():
    """Compute the two missing prefix caches after deterministic visit removal."""
    from physics import fit_lightcurve
    p,c=meta()
    p=p[(p.survey=='ZTF')&(p.status=='later')&p.z.isna()].copy()
    p['catalog']=supplement(p)
    p=p[p.catalog.notna()]
    for day in [30,60]:
        dst=DEST/f'z_{day}_thin.parquet'
        if dst.exists():
            continue
        rows=[]
        for k,r in p.iterrows():
            a=thin(c[k],k)
            a=a[a[:,0]-a[0,0]<=day]
            q=fit_lightcurve(a,'ZTF',[r.ext0,r.ext1],r.catalog)
            rows.append({'known_'+key:v for key,v in q.items()})
        f=pd.DataFrame(rows,index=p.index)
        assert np.allclose(f.known_salt_z,p.catalog)
        f.to_parquet(dst)
        print('thin prefixes',day,len(rows),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        make()

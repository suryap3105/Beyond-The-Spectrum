"""Stage 1. Only explicit measurement and identity columns are permitted."""
from go_common import *
import pyarrow.parquet as pq
import pandas as pd,numpy as np
import blind_adapter as ba
D=Q/'extraction'
def extract():
    frozen()
    ids,r=manifest()
    Q.mkdir()
    D.mkdir()
    save(D/'start.json',dict(**stamp(),label_projection=False,attempt=1))
    p=lock_path()
    cols='oid parent pid mjd band flux sigma ebv ra_deg dec_deg peak_year source n trigger'.split()
    f=pq.ParquetFile(p)
    assert all(k in f.schema_arrow.names for k in cols)
    v=f.read(columns=cols,use_threads=False,use_pandas_metadata=False).to_pandas(ignore_metadata=True)
    assert set(v)==set(cols) and set(v.oid)==set(ids)
    assert not v.duplicated(['oid','pid','band']).any()
    meta='parent ebv ra_deg dec_deg peak_year source n trigger'.split()
    g=v.groupby('oid')
    assert g[meta].nunique(dropna=False).eq(1).all().all()
    m=g[meta].first().loc[ids].copy()
    assert m.parent.notna().all() and m.parent.is_unique and m.n.eq(g.size()).all()
    assert m.peak_year.isin([2024,2025]).all() and m.source.notna().all()
    assert np.isfinite(m[['ra_deg','dec_deg','trigger']]).all().all()
    assert m.ra_deg.between(0,360).all() and m.dec_deg.between(-90,90).all()
    assert np.allclose(m.trigger,g.mjd.min(),rtol=0,atol=1e-7)
    assert (g.mjd.max()-g.mjd.min()).le(90).all()
    m=m.drop(columns='parent').rename(columns={'n':'raw_n','ra_deg':'ra','dec_deg':'dec'})
    m['idx']=range(len(m));m['zp']=27.5;m['survey']='ZTF'
    m['ext0']=3.3*m.ebv;m['ext1']=2.29*m.ebv
    rows=[]
    for i,key in enumerate(ids):
        x=ba.episode(g.get_group(key)[['mjd','band','flux','sigma']].to_numpy(float))
        m.loc[key,['n','bands','start']]=[len(x),len(set(x[:,1])),x[0,0] if len(x) else np.nan]
        if len(x):rows.append(np.c_[np.full(len(x),i),x])
    for k in ['bands','n']:m[k]=m[k].astype(int)
    visits=pd.DataFrame(np.vstack(rows),columns=['idx','mjd','band','flux','sigma'])
    visits['idx']=visits.idx.astype(int)
    visits.to_parquet(D/'detections.parquet',index=False)
    m.to_parquet(D/'parents.parquet')
    m[['idx','ra','dec']].to_csv(D/'centres.csv',index=False,lineterminator='\n')
    counts=m.n.to_numpy()
    def describe(x):
        return np.stack([x.mean(axis=-1),*np.quantile(x,[.25,.50,.75],axis=-1)],axis=-1)
    rng=np.random.default_rng(1472026)
    dist=np.concatenate([describe(rng.choice(counts,size=(500,len(m)))) for _ in range(40)])
    summary=dict(n=len(m),raw=len(v),prefix=len(visits),empty=int((m.n==0).sum()),
        bands_2=int(m.bands.eq(2).sum()),two_band_rate=interval(m.bands.eq(2).sum(),len(m)),
        visits=dict(zip(['mean','q25','median','q75'],np.vstack([describe(counts),np.quantile(dist,[.025,.975],axis=0)]).T.tolist())),
        missing_ebv=int((~np.isfinite(m.ebv)).sum()),years=m.peak_year.value_counts().to_dict(),source=m.source.value_counts().to_dict())
    save(D/'quality.json',summary)
    seal(D,columns=cols,sealed_sha256=r['sealed_sha256'],identity_equal=True,labels=False,complete_foreground=summary['missing_ebv']==0)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':extract()

"""Regenerate detection-only inputs where previously supplied extended flux is removed."""
from extend_features import *
def main():
    p,c,f=data()
    later=p[p.status=='later']
    for view,mode,key in [('base','free','plain_free'),('thin','fixed','plain')]:
        a=pd.read_parquet(OUT/f'physical_{view}_{mode}.parquet').loc[later.index]
        for k in later.index.intersection(list(f)):
            r=later.loc[k]
            if mode=='free' and np.isfinite(r.z):continue
            z=r.catalog if mode=='fixed' else np.nan
            row=one(degrade(c[k],k,view),np.array([r.ext0,r.ext1]),z,EMPTY)
            a.loc[k]=pd.Series(row).reindex(a.columns)
        if mode=='free':a=a.loc[later.z.isna()]
        a.to_parquet(OUT/f'physical_{view}_{key}.parquet')
        print(view,key,a.shape,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

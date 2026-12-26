"""Generate only training variants for a specific calendar boundary."""
from photometry import vectors,compute,development
from learning import *

def examples(v,fit,year):
    rng=np.random.default_rng([SEED,year])
    latest=fit.index[fit.peak_year==fit.peak_year.max()]
    gaps=np.concatenate([np.diff(v[p][:,0]) for p in latest])
    gaps=gaps[gaps>0]
    assert len(gaps)
    for p in fit.index:
        a=v[p]
        assert a[:,0].max()<before(year)
        drop=rng.uniform(.1,.5)
        copies=[a[rng.random(len(a))>=drop],a[a[:,1]!=rng.integers(2)]]
        width=rng.choice(gaps)
        start=rng.uniform(a[0,0],a[-1,0])
        copies.append(a[(a[:,0]<start)|(a[:,0]>=start+width)])
        for k,item in enumerate(copies):
            yield (p+"#"+str(k),item)

def generate(years):
    t=read_features()
    q=development()
    v=vectors(q)
    for year in years:
        if year not in [2019,*POOL,2024]:raise ValueError(year)
        x,val=sets(t,year)
        assert set(x.index).isdisjoint(val.index)
        f=compute(examples(v,x,year))
        f["parent"]=f.index.str.split("#").str[0]
        f["copy"]=f.index.str.split("#").str[1].astype(int)
        f=f.reset_index(drop=True)
        assert set(f.parent)==set(x.index) and f.groupby("parent").size().eq(3).all()
        f.to_parquet(f"data/processed/train_copies_{year}.parquet",index=False)
        save(f.groupby(["copy","g_status","r_status"]).size().reset_index(name="N"),f"training_support_{year}.csv")
        print(year,len(x),len(f),flush=True)
if __name__=="__main__":
    approved()
    with run(6,"6.2-augmentation",PLAN):
        generate([int(arg) for arg in sys.argv[1:]] or [2019,*POOL])

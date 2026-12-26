"""Five registered training seeds. Reuse only identical band inputs to the deterministic Villar fit."""
from work import *
from concurrent.futures import ProcessPoolExecutor
import villar,augment
ml=exp.ml

def solve(key):
    return villar.fit(*np.frombuffer(key,dtype=np.float64).reshape(-1,3).T)
def copies(v,x,seed):
    old=augment.SEED
    try:
        augment.SEED=seed
        for year in exp.YEARS:
            f,_=ml.sets(x,year)
            for name,a in augment.examples(v,f,year):
                keys=tuple(np.ascontiguousarray(a[a[:,1]==b][:,[0,2,3]],dtype=np.float64).tobytes() for b in (0,1))
                yield year,name,a,keys
    finally:augment.SEED=old
def fit_set(x,curves,v,seed,log):
    tables={}
    for year,name,a,keys in copies(v,x,seed):
        g,r=[curves[k] for k in keys]
        p,ix=name.split("#")
        row=dict(parent=p,copy=int(ix),g_status=g.status,r_status=r.status,**villar.combine(g,r),**exp.basic(a))
        tables.setdefault(year,[]).append(row)
    for yr,rows in tables.items():
        q=pd.DataFrame(rows)
        fit,_=ml.sets(x,yr)
        require(len(q)==3*len(fit) and set(q.parent)==set(fit.index) and q.groupby("parent").size().eq(3).all(),"Copy parents")
        if seed==SEED:
            orig=pd.read_parquet(f"data/processed/train_copies_{yr}.parquet")
            pd.testing.assert_frame_equal(orig[q.columns.difference(FEATURES)],q[q.columns.difference(FEATURES)],check_dtype=False,check_exact=True)
        tab=q.set_index("parent").join(fit[["y","family"]],validate="many_to_one")
        log.append(dict(seed=seed,year=yr,train=len(fit),train_Ibc=int(fit.y.sum()),copies=len(q),
                   original_exact=seed==SEED,copy_hash=hashlib.sha256(pd.util.hash_pandas_object(q).values.tobytes()).hexdigest()))
        tables[yr]=pd.concat([fit,tab])
    return tables
def train(seed,x,tables,cols,year,k):
    original=ml.SEED
    try:
        ml.SEED=seed
        _,g=ml.sets(x,year)
        model=ml.train_model(tables[year],cols,k,"Ibc")
        require(model.feature_name()==cols and model.params["seed"]==seed,"Booster setting")
        return pd.Series(exp.quantize(model.predict(g[cols].to_numpy(float),num_threads=1)),index=g.index)
    finally:ml.SEED=original
def configs():
    k=read(LADDER,"tuning_B").query("selected").set_index("fold")
    return {yr:(int(r.leaves),int(r.rounds)) for yr,r in k.iterrows()}
def execute(out):
    z,dev,m=inputs()
    obs=pd.read_parquet(DEV,columns=["parent","mjd","band","flux","sigma","magpsf","pid"])
    v={p:s[["mjd","band","flux","sigma","magpsf"]].to_numpy(float) for p,s in obs.sort_values(["parent","mjd","pid"]).groupby("parent")}
    x=ml.read_features().join(read(LADDER,"basic").set_index("parent"))
    spec=configs()
    unique={}
    for seed in D["seeds"]:
        for yr,name,a,keys in copies(v,x,seed):
            for b in keys:unique[b]=None
    print(len(unique),"distinct deterministic band fits",flush=True)
    with ProcessPoolExecutor(max_workers=7) as pool:
        keys=list(unique)
        for i,result in enumerate(pool.map(solve,keys,chunksize=32)):
            unique[keys[i]]=result
            if i and i%10000==0:print("Fitted",i,flush=True)
    logs=[]
    result=z[["fold","y","unmatched_exact","registry_screen"]].copy()
    for seed in D["seeds"]:
        tables=fit_set(x,unique,v,seed,logs)
        values=pd.concat([train(seed,x,tables,exp.columns(["B"]),year,k) for year,k in spec.items()]).sort_index()
        require(values.index.equals(z.index) and values.between(0,1).all(),"Seed coverage")
        if seed==SEED:require(values.equals(z.raw),"Original B seed did not reproduce")
        result[str(seed)]=values
        print("Completed",seed,flush=True)
    save(out,"folds",logs)
    save(out,"seed_predictions",result.reset_index())
if __name__=="__main__":
    with run("seeds") as out:execute(out)

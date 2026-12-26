"""Blinded, parent-held-out training for hierarchy and direct Ibc models."""
from base104 import *
from concurrent.futures import ProcessPoolExecutor
def init():
    global H,X,Y,T,L,F,Q,ORIG,VALID,BLIND
    H,X,Y,T,L,F=roster()
    Q=H.Q_D.values
    ORIG=H.original.values
    VALID=H.ok_gr.values[L]
    BLIND=matrix(X,cols("blind"))
def train(item):
    fam,pop,view=item
    a=matrix(X,cols(view))
    inner=np.full((5,len(T),3),np.nan)
    oof=np.full((len(T),3),np.nan)
    later=np.full((len(L),3),np.nan)
    rows=[]
    for n,held in enumerate(EX):
        pos=np.flatnonzero(np.isin(F[T],held) if held else VALID)
        val=T[pos] if held else L[pos]
        t,w=split_weights(Y,T[~np.isin(F[T],held)],ORIG,Q,pop)
        assert not np.intersect1d(val,t).size
        seed=SEED+(held[0] if len(held)==1 else n if n else 5)
        for j,stage in enumerate(STAGES):
            m,sub=trainstage(fam,stage,a,Y,t,w,seed)
            raw=m.predict_proba(a[val])[:,1]
            if not held:
                later[pos,j]=raw
                joblib.dump(m,fitted(item,stage),compress=2)
            elif len(held)==1:oof[pos,j]=raw
            else:
                for k in held:
                    keep=F[val]!=k
                    inner[k,pos[keep],j]=raw[keep]
            rows.append(dict(name=tag(item),stage=stage,exclusion=n,n=len(sub),Ia=sum(Y[sub]==0),II=sum(Y[sub]==1),
                 Ibc=sum(Y[sub]==2),targets=len(pos),seed=seed,train_hash=hashlib.sha256("|".join(H.index[sub]).encode()).hexdigest()))
    assert np.isfinite(oof).all() and np.isfinite(later[VALID]).all()
    for k,a1 in enumerate(inner):
        assert np.isfinite(a1[F[T]!=k]).all() and np.isnan(a1[F[T]==k]).all()
    np.savez_compressed(RAW/(tag(item)+".npz"),ids=H.index[np.r_[T,L]].to_numpy(str),inner=inner,oof=oof,later=later)
    pd.DataFrame(rows).to_csv(RAW/(tag(item)+".csv"),index=False)
    print("Nested",tag(item),flush=True)
def variation(args):
    fam,kind,k=args
    rng=np.random.default_rng(104440+k)
    ix=T
    seed=SEED+5
    if kind=="parents":
        bins=[T[(Y[T]==c)&(Q[T]==q)&(ORIG[T]==o)] for c in range(3) for q in [0,1] for o in [0,1]]
        ix=np.sort(np.concatenate([rng.choice(v,len(v)) for v in bins if len(v)]))
    elif kind=="seeds":seed=SEED+800+k
    else:raise ValueError(kind)
    t,w=split_weights(Y,ix,ORIG,Q,"preserve")
    p=[]
    for stage in ["flat"]+STAGES:
        m,_=trainstage(fam,stage,BLIND,Y,t,w,seed)
        z=m.predict_proba(BLIND[L[VALID]])
        p.append(z if stage=="flat" else z[:,1:])
    return fam,kind,k,np.column_stack(p)
def main():
    for d in (R,M,RAW):d.mkdir(parents=True,exist_ok=True)
    stamp=hashlib.sha256("".join(B.sha(p) for p in [PRE/"reproduction.json",HERE/"design.json",HERE/"base104.py",HERE/"train104.py"]).encode()).hexdigest()
    log=RAW/"training.sha256"
    if log.exists() and log.read_text()!=stamp:raise ValueError("Training definition changed")
    log.write_text(stamp)
    with ProcessPoolExecutor(6,initializer=init) as ex:
        todo=[item for item in tasks() if not (RAW/(tag(item)+".csv")).exists()]
        list(ex.map(train,todo))
        df=pd.concat([pd.read_csv(RAW/(tag(item)+".csv")) for item in tasks()])
        assert len(df)==len(tasks())*48
        df.to_csv(R/"fits.csv",index=False)
        print("Nested fits",len(df),flush=True)
        batches=[(fam,kind,k) for kind,n in [("seeds",12),("parents",48)] for k in range(n) for fam in FAMILIES]
        results={}
        for i,(fam,kind,k,v) in enumerate(ex.map(variation,batches),1):
            results.setdefault(fam+"_"+kind,[]).append(v)
            if i%12==0:print("Replicate sets",i,"/",len(batches),flush=True)
        h,x,y,tr,te,f=roster()
        np.savez_compressed(R/"training_variation.npz",ids=h.index[te[h.ok_gr.values[te]]].to_numpy(str),**{k:np.stack(v) for k,v in results.items()})
if __name__=="__main__":main()

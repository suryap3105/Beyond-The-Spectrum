"""Matched refits. No outcome-file access. Cache only needed held-out probabilities."""
from base105 import *
from concurrent.futures import ProcessPoolExecutor
def init():
    global H,X,Y,T,L,FOLD,SIDE,Q,O
    H,X,Y,T,L,FOLD,SIDE=layout()
    Q=H.Q_D.values
    O=H.original.values
def compact(fam,seed):
    m=model(fam,seed)
    if fam=="lgb":
        m.set_params(n_estimators=12,learning_rate=.17,max_depth=4,num_leaves=9,max_bin=31,colsample_bytree=.65)
    else:
        m.set_params(extratreesclassifier__n_estimators=32,extratreesclassifier__max_depth=12,extratreesclassifier__max_features=9)
    return m
def train_columns(a,fam,t,w,v,seed,small,save=None):
    scores=[]
    for stage in STAGES:
        sub=Y[t]!=0 if stage=="within" else np.ones(len(t),bool)
        labels=Y[t[sub]] if stage=="flat" else (Y[t[sub]]!=0 if stage=="cc" else Y[t[sub]]==2).astype(int)
        m=compact(fam,seed) if small else model(fam,seed)
        weights=w[sub]/w[sub].mean()
        arg="sample_weight" if fam=="lgb" else "extratreesclassifier__sample_weight"
        m.fit(a[t[sub]],labels,**{arg:weights})
        p=m.predict_proba(a[v])
        scores.append(p if stage=="flat" else p[:,1:])
        if save:joblib.dump(m,save.parent/(save.name+"_"+stage+".joblib"),compress=2)
    return np.column_stack(scores)
def bag(ids,rng):
    if rng is None:return ids
    strata=Y[ids]*4+2*O[ids]+Q[ids].astype(int)+FOLD[ids]*12
    return np.sort(np.concatenate([rng.choice(j,len(j)) for k in np.unique(strata) if len(j:=ids[strata==k])]))
def partition(mode,k,mask):
    outer=4 if mode=="screen" else k%5
    idx=lambda a:T[FOLD[T]==((outer+a)%5)]
    train=np.r_[idx(1),idx(2)]
    if mode=="screen":train=np.r_[train,idx(3)]
    both=idx(4 if mode=="screen" else 3)
    sets=[np.sort(train),both[SIDE[both]==0],both[SIDE[both]==1],idx(4) if mode!="screen" else np.array([],int),idx(0)]
    if mask!=130:sets=[sets[0]]+[v[H.redshift.values[v]>0] for v in sets[1:]]
    assert len(np.unique(np.concatenate(sets)))==sum(map(len,sets))
    rng=np.random.default_rng(D["seed"]+400+k) if mode=="boot" else None
    return [bag(v,rng) for v in sets]
def fit_bank(a,train,v,seed,small,save=False):
    data=np.empty((2,3,2,len(v),6))
    ledger=[]
    for pop_no,pop in enumerate(D["populations"]):
        t,w=split_weights(Y,train,O,Q,pop)
        for fi,fam in enumerate(D["families"]):
            for branch in [-1,0,1]:
                ids=Q[t]==branch if branch>=0 else np.ones(len(t),bool)
                targets=Q[v]==branch if branch>=0 else np.ones(len(v),bool)
                tt=t[ids];count=np.bincount(Y[tt],minlength=3)
                borrowed=bool(branch>=0 and count.min()<25)
                ledger.append([fi,pop_no,branch,len(tt),*count,int(borrowed)])
                if borrowed:
                    data[fi,pop_no,1,targets]=data[fi,pop_no,0,targets]
                else:
                    path=DEV/f"model_{fi}_{pop_no}_{branch}" if save else None
                    data[fi,pop_no,int(branch>=0),targets]=train_columns(a,fam,tt,w[ids],v[targets],seed,small,path)
    assert np.isfinite(data).all() and np.allclose(data[...,:3].sum(-1),1.)
    return data,np.asarray(ledger,int)
def job(arg):
    mode,k=arg
    mask=k if mode=="screen" else 130
    out=CACHE/f"{mode}_{k:03}.npz"
    if out.exists():
        with np.load(out,allow_pickle=False) as z:
            if z["stamp"].item()!=B.sha(R/"plan.json"):raise ValueError("Different study cache")
        return
    a=features(X,mask)
    train,cal,cut,select,test=partition(mode,k,mask)
    assert not np.intersect1d(train,np.r_[cal,cut,select,test]).size
    v=np.r_[cal,cut,select,test]
    seed=D["seed"]+(0 if mode=="screen" else k+(500 if mode=="boot" else 20))
    data,log=fit_bank(a,train,v,seed,mode=="screen")
    anchor={}
    if mode=="screen" and mask<128:
        t,w=split_weights(Y,train,O,Q,"preserve")
        extra=[]
        for s in (seed+1,seed+2):
            m=compact("lgb",s)
            m.fit(a[t],Y[t],sample_weight=w/w.mean())
            extra.append(m.predict_proba(a[v]))
        anchor["extra"]=np.stack(extra)
    part=out.with_suffix(".part.npz")
    np.savez_compressed(part,training=train,idx=v,sizes=np.array(list(map(len,[cal,cut,select,test]))),scores=data,
              log=log,seed=seed,stamp=B.sha(R/"plan.json"),**anchor)
    part.replace(out)
def main():
    locked(R/"plan.json")
    jobs=[("outer",j) for j in range(5)]+[("screen",130)]+[("screen",j) for j in range(130)]
    for j in range(25):jobs.insert(min(len(jobs),6+6*j),("boot",j))
    with ProcessPoolExecutor(6,initializer=init) as pool:
        for i,_ in enumerate(pool.map(job,jobs),1):
            if i==5 or i%10==0 or i==len(jobs):print("Completed banks",i,"/",len(jobs),flush=True)
    print("All held-out predictions available",flush=True)
if __name__=="__main__":main()

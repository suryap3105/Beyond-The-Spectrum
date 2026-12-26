"""Full paired LGB refits, preserving parent folds and conditioning on stratum sizes."""
from base import *
from probes import folds,matrix,train
from concurrent.futures import ProcessPoolExecutor

def init():
    global A,H,Y,TE,OLD,FOLD,GROUPS,TESTS
    H,x,Y,TE=dataset()
    A=matrix(x,"gr+z")
    OLD=H.prior_support.to_numpy()
    flavor=np.select([H.original,H.new_dated],[0,1],default=2)
    FOLD=folds(Y,np.flatnonzero(H.archival),OLD,flavor)
    train_ix=np.flatnonzero(H.dated)
    GROUPS=[]
    for category in [0,1]:
        bins=[]
        for k in range(5):
            for c in range(3):
                for flag in [0,1]:
                    ix=train_ix[(FOLD[train_ix]==k)&(Y[train_ix]==c)&(OLD[train_ix]==flag)&(flavor[train_ix]==category)]
                    if len(ix): bins.append(ix)
        GROUPS.append(bins)
    H,Y=join_labels(H,Y,TE)
    eligible=(Y[TE]>=0)&H.ok_gr.to_numpy()[TE]
    TESTS={"extra":TE[eligible&~OLD[TE]],"matched":TE[eligible&OLD[TE]],"usable":TE[eligible],
           "extra_2026":TE[eligible&~OLD[TE]&H.year.iloc[TE].eq(2026).to_numpy()]}

def one(k):
    rng=np.random.default_rng(SEED+10000+k)
    old,new=[np.sort(np.concatenate([rng.choice(v,len(v),replace=True) for v in bins])) for bins in GROUPS]
    samples={g:resample(rng,Y,j) for g,j in TESTS.items()}
    sets=np.concatenate(list(samples.values()))
    out={"draw":k}
    for name,t in [("original",old),("dated",np.r_[old,new])]:
        m,temp,cut,_=train(A,Y,t,old,FOLD,"lgb",seed=SEED+k*13)
        prob=calibrated(m.predict_proba(A[sets]),temp)
        d=decisions(prob,cut)
        out[name+"_cut"]=cut
        i=0
        for group,ix in samples.items():
            sl=slice(i,i+len(ix))
            met=assess(Y[ix],prob[sl],d[sl])
            for field in ("AP","partial","low","TP","FP","loss"):
                out[name+"_"+group+"_"+field]=met[field]
            i+=len(ix)
    for key in list(out):
        if key.startswith("dated_"):
            out["delta_"+key[6:]]=out[key]-out["original_"+key[6:]]
    return out

if __name__=="__main__":
    if not (R/"seal.json").exists():raise ValueError("Freeze point predictions first")
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--replicates",type=int,default=200)
    ap.add_argument("--workers",type=int,default=5)
    args=ap.parse_args()
    (R/"batches").mkdir(exist_ok=True)
    tag=sha(R/"seal.json")[:12]+sha(Path(__file__))[:12]
    allrows=[]
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        for start in range(0,args.replicates,10):
            p=R/"batches"/(tag+str(start)+".csv")
            num=min(10,args.replicates-start)
            if not p.exists() or len(pd.read_csv(p))!=num:
                t=pd.DataFrame(pool.map(one,range(start,start+num)))
                t.to_csv(p,index=False)
            allrows.append(pd.read_csv(p))
            print(start+num,"full refits",flush=True)
    t=pd.concat(allrows)
    assert list(t.draw)==list(range(args.replicates))
    t.to_csv(R/"retraining.csv",index=False)
    q=t.quantile([.025,.5,.975]).T
    q.to_csv(R/"retraining_intervals.csv")
    print(q.loc[["delta_extra_AP","delta_extra_low","delta_matched_AP","delta_usable_AP"]].round(4))

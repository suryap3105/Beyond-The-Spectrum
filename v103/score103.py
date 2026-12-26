"""Audit fixed policies only after the forecast seal. Later outcomes never tune the policies."""
from core103 import *
from cal103 import key,candidate
from prospective import evaluate,GATES
from score import groups
from score102 import ranks

def load():
    checkseal()
    h,x,y,tr,te,f=roster()
    with np.load(R/"forecast.npz",allow_pickle=False) as a:
        assert np.array_equal(h.index[np.r_[tr,te]],a["ids"])
        p,d,names=a["p"],a["d"],a["keys"]
        assert np.array_equal(names,pd.read_csv(R/"arms.csv").key)
    h,y=B.join_labels(h,y,te)
    q=h.Q_D.values
    orig=h.original.values[tr]
    matched=h.prior_support.values
    hist={"dated":np.ones(len(tr),bool),"original":orig,"new":~orig,"well":q[tr],"sparse":~q[tr],
          "original_sparse":orig&~q[tr],"original_matched":orig&matched[tr],
          "matched":matched[tr],"extra":~matched[tr],"original_extra":orig&~matched[tr]}
    g=groups(h,y,te)
    later={k:g[k] for k in ("enrolled","usable","matched","extra","dense","short","host","usable_2025",
                "usable_2026","extra_2025","extra_2026","matched_2025","matched_2026")}
    later.update(sparse=g["usable"]&~q[te],well=g["usable"]&q[te],unknown_z=g["usable"]&~h.redshift.gt(0).values[te])
    preds={"history":{k:(a[:len(tr)],b[:len(tr)]) for k,a,b in zip(names,p,d)},
           "later":{k:(a[len(tr):],b[len(tr):]) for k,a,b in zip(names,p,d)}}
    for name,(p,d) in B.get_controls(h,te).items():
        if name in ["F0","V10"]:preds["later"][name]=p,d
    with np.load(C.R/"predictions.npz",allow_pickle=False) as a:
        assert np.array_equal(a["later"],h.index[te])
        for fam in D["families"]:
            for view in ["base","full"]:
                name=fam+"__"+view
                preds["later"]["V102_"+name]=a[name+"__prob"],a[name+"__decision"]
    f0,s=preds["later"]["F0"]
    assert np.array_equal(g["matched"],g["usable"]&(s>=0))
    for name,(p,d) in list(preds["later"].items()):
        if name.startswith("V102_") or name in [fn(fam,view=v) for fam in D["families"] for v in ("blind","base","peak","rich","full") for fn in (candidate,key)]:
            preds["later"]["F0_then_"+name]=np.where(s[:,None]>=0,f0,p),np.where(s>=0,s,d)
    return h,y,tr,te,f,{"history":hist,"later":later},preds

def stats(t,p,d):
    m=B.assess(t,p,d)
    a=d>=0
    prob=p[a,2]
    true=t[a]==2
    bins=np.minimum((prob*10).astype(int),9)
    n=np.bincount(bins,minlength=10)
    pred=np.bincount(bins,weights=prob,minlength=10)
    observed=np.bincount(bins,weights=true.astype(float),minlength=10)
    m.update(coverage=a.mean(),predicted=prob.mean(),observed=true.mean(),ECE=np.abs(pred-observed).sum()/len(prob),
        miss_to_Ia=sum((t==2)&(d==0)),miss_to_II=sum((t==2)&(d==1)),miss_abstain=sum((t==2)&~a),
        Ibc_top_missed=sum((t==2)&(d<2)&a&(p.argmax(1)==2)),FP_Ia=sum((t==0)&(d==2)),FP_II=sum((t==1)&(d==2)))
    return m,n,pred,observed
def contrasts(fam,view):
    def spec(r="pool",a="temperature",c="shared",o="dated"):
        return key(fam,"preserve",view,r,a,c,o)
    ctrl=spec();test=candidate(fam,view)
    return {"complete":(ctrl,test),"experts":(ctrl,spec("split")),
         "local_temperature":(ctrl,spec("pool","local")),"partial_pooling":(ctrl,spec("pool","partial")),
         "partial_given_split":(spec("split"),spec("split","partial")),
         "cut_given_split_partial":(spec("split","partial"),test),
         "cut_given_pooled":(ctrl,spec(c="guarded")),
         "role_origin":(test,spec("split","partial","guarded","original")),
         "original_to_expanded":(key(fam,"original",view),key(fam,"expanded",view)),
         "expanded_to_preserve":(key(fam,"expanded",view),ctrl),
         "temperature":(spec(a="raw"),ctrl)}
def summarize():
    h,y,tr,te,f,groups_by,pred=load()
    rows=[];rel=[];sub=[];gates=[]
    for cohort,index in [("history",tr),("later",te)]:
        for name,(p,d) in pred[cohort].items():
            truth=y[index]
            if cohort=="history":assert (d>=0).all()
            for group,use in groups_by[cohort].items():
                if not (use&(d>=0)).any():continue
                m,n,prob,obs=stats(truth[use],p[use],d[use])
                ident=dict(cohort=cohort,group=group,key=name)
                rows.append(dict(**ident,**m))
                if group in ("original","dated","original_sparse","matched","extra","usable","enrolled","sparse","well"):
                    for k in np.flatnonzero(n):
                        rel.append(dict(**ident,bin_lower=k/10,n=n[k],Ibc=int(obs[k]),observed=obs[k]/n[k],predicted=prob[k]/n[k]))
                if group in ("original","dated","matched","enrolled"):
                    for field,ok in evaluate(m).items():
                        gate,sign=GATES[field]
                        gates.append(dict(**ident,metric=field,value=m[field],limit=gate,relation=">=" if sign>0 else "<=",passed=ok))
                if group in ("matched","extra","original","usable","enrolled"):
                    labels=h.subtype.values[index]
                    for subtype in sorted(set(labels[use&(truth==2)].astype(str))|{"SN IIb"}):
                        j=use&(labels==subtype)
                        if j.any():
                            sub.append(dict(**ident,subtype=subtype,n=sum(j),as_Ia=sum(d[j]==0),as_II=sum(d[j]==1),
                                       as_Ibc=sum(d[j]==2),abstain=sum(d[j]<0)))
    df=pd.DataFrame(rows)
    for name,table in [("metrics",df),("reliability",rel),("subtypes",sub),("gates",gates)]:
        pd.DataFrame(table).to_csv(R/(name+".csv"),index=False)
    print("Scored",len(df),"comparisons",flush=True)
    lookup=df.set_index(["cohort","group","key"])
    differences=[]
    for fam in D["families"]:
        for view in ("blind","base"):
            pairs=contrasts(fam,view)
            if view=="base":
                for v in ["blind","peak","mask","rich","full"]:
                    pairs["view_"+v]=(candidate(fam,"base"),candidate(fam,v))
            for label,(left,right) in pairs.items():
                for cohort,gs in groups_by.items():
                    for group in gs:
                        a=lookup.loc[(cohort,group,left)]
                        b=lookup.loc[(cohort,group,right)]
                        fields=["AP","low","TP","FP","recall","precision_083","FPR","macro_F1","loss","balanced","brier","ECE"]
                        differences.append(dict(cohort=cohort,group=group,family=fam,view=view,factor=label,before=left,after=right,
                            **{k:b[k]-a[k] for k in fields}))
    pd.DataFrame(differences).to_csv(R/"effects.csv",index=False)
    ci=[]
    for cohort,index,gs in [("history",tr,["original","dated","original_sparse","original_matched","sparse"]),
                            ("later",te,["usable","matched","extra","extra_2025","extra_2026"])]:
        for group in gs:
            mask=groups_by[cohort][group]
            t=y[index][mask]
            rng=np.random.default_rng(103040)
            cnt=np.ones((1001,len(t)),np.int16)
            for k in range(1,len(cnt)):
                cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
            for fam in D["families"]:
                for view in ["blind","base"]:
                    pairs=contrasts(fam,view)
                    cache={}
                    for label in ["complete","experts","partial_given_split","cut_given_split_partial","role_origin"]:
                        left,right=pairs[label]
                        for arm in (left,right):
                            if arm in cache:continue
                            p,d=pred[cohort][arm]
                            pos=(d[mask]==2)
                            scored=ranks(t,p[mask,2],cnt)
                            rec=cnt[:,pos&(t==2)].sum(1)/sum(t==2)
                            fp=cnt[:,pos&(t!=2)].sum(1)/sum(t!=2)
                            cache[arm]=np.column_stack([scored,rec,fp])
                        delta=cache[right]-cache[left]
                        low,high=np.quantile(delta[1:],[.025,.975],axis=0)
                        for i,name in enumerate(["AP","low","recall","FPR"]):
                            ci.append(dict(cohort=cohort,group=group,family=fam,view=view,factor=label,metric=name,
                                    before=left,after=right,delta=delta[0,i],lower=low[i],upper=high[i]))
            print("Paired",cohort,group,flush=True)
    ci=pd.DataFrame(ci)
    ci.to_csv(R/"paired.csv",index=False)
    screen=[]
    for fam in D["families"]:
        def hv(g):return lookup.loc[("history",g,candidate(fam))]
        def delta(g,field):return hv(g)[field]-lookup.loc[("history",g,key(fam))][field]
        z=ci[(ci.cohort=="history")&(ci.group=="original")&(ci.family==fam)&(ci.view=="blind")&(ci.factor=="complete")].set_index("metric")
        checks={"AP_lower":z.loc["AP","lower"]>0,"recall_lower":z.loc["recall","lower"]>0,
                "low_sparse":delta("original_sparse","low")>=0,"low_dated":delta("dated","low")>=0,
                "matched_AP":delta("original_matched","AP")>=-.01,"ECE":delta("original","ECE")<=.01,
                "loss":delta("original","loss")<=.025,"support":delta("original","coverage")>=0,
                "precision_083":hv("original").precision_083>=.70,"FPR":hv("original").FPR<=.04}
        screen.append(dict(family=fam,passed=all(checks.values()),**checks))
    pd.DataFrame(screen).to_csv(R/"screen.csv",index=False)
    print(pd.DataFrame(screen).to_string(index=False))
if __name__=="__main__":summarize()

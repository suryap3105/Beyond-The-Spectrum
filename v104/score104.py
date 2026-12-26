"""Post-seal evaluation. Later data are stress tests, never training or selection."""
from policy104 import *
from score103 import stats
from score import groups
from score102 import ranks
from prospective import evaluate,GATES
from sklearn.metrics import average_precision_score

def read_scores():
    sealed()
    h,x,y,tr,te,f=roster()
    h,y=B.join_labels(h,y,te)
    orig=h.original.values[tr];q=h.Q_D.values;prior=h.prior_support.values
    hist={"dated":np.ones(len(tr),bool),"original":orig,"new":~orig,"sparse":~q[tr],"well":q[tr],
        "original_sparse":orig&~q[tr],"original_matched":orig&prior[tr],"extra":~prior[tr],"matched":prior[tr]}
    g=groups(h,y,te)
    late={k:g[k] for k in ("enrolled","usable","matched","extra","host","short","dense","usable_2025","usable_2026","extra_2025","extra_2026")}
    late.update(sparse=g["usable"]&~q[te],well=g["usable"]&q[te],no_z=g["usable"]&~h.redshift.gt(0).values[te])
    with np.load(R/"predictions.npz",allow_pickle=False) as a:
        p,d,names=a["p"],a["d"],list(a["keys"])
        assert np.array_equal(a["ids"],h.index[np.r_[tr,te]])
    pred={"history":{},"later":{}}
    for name,v,u in zip(names,p,d):
        pred["history"][name]=v[:len(tr)],u[:len(tr)]
        pred["later"][name]=v[len(tr):],u[len(tr):]
    return h,y,tr,te,{"history":hist,"later":late},pred
def binary(t,s):
    t=t.astype(int)
    n=len(t)
    if n==0:return {}
    b=np.minimum((s*10).astype(int),9)
    ece=np.abs(np.bincount(b,weights=s-t,minlength=10)).sum()/n
    return dict(n=n,positive=sum(t),AP=average_precision_score(t,s) if t.any() else np.nan,
       observed=t.mean(),predicted=s.mean(),brier=np.mean((s-t)**2),ECE=ece,
       loss=-np.log(np.where(t==1,s,1-s).clip(1.e-12)).mean())
def components(t,p,d):
    a=p[:,1]+p[:,2]
    b=divide(p[:,2],a)
    real=t==2
    cc=t!=0
    missed=real&(d!=2)
    # Counterfactual 0.5 stage errors are disjoint. Actual losses use the locked decision.
    top=p.argmax(1)
    return dict(Ibc=sum(real),first_below_half=sum(real&(a<.5)),second_below_half=sum(real&(a>=.5)&(b<.5)),
       both_above_half=sum(real&(a>=.5)&(b>=.5)),TP=sum(real&(d==2)),
       recovered_below_gate=sum(real&(a<.5)&(d==2)),miss_gate=sum(missed&(a<.5)),
       miss_conditional=sum(missed&(a>=.5)&(b<.5)),miss_cut=sum(missed&(a>=.5)&(b>=.5)),
       missed_top_Ia=sum(missed&(top==0)),missed_top_II=sum(missed&(top==1)),missed_top_Ibc=sum(missed&(top==2)))
def previous(h,te,pred):
    cont=B.get_controls(h,te)
    prior={k:cont[k] for k in ("F0","V10")}
    with np.load(C.R/"predictions.npz",allow_pickle=False) as a:
        assert np.array_equal(h.index[te],a["later"])
        for fam in FAMILIES:
            for view in ("base","full"):
                stem=fam+"__"+view
                prior["V102_"+stem]=a[stem+"__prob"],a[stem+"__decision"]
    from cal103 import candidate
    with np.load(V.R/"forecast.npz",allow_pickle=False) as a:
        ids=a["ids"][-len(te):]
        assert np.array_equal(ids,h.index[te])
        p=a["p"];d=a["d"];names=list(a["keys"])
        for fam in FAMILIES:
            i=names.index(candidate(fam))
            prior["V103_split_"+fam]=p[i,-len(te):],d[i,-len(te):]
    before,rule=prior["F0"]
    for name,(p,d) in list(prior.items())+list(pred.items()):
        if name in ["F0","V10"]:continue
        prior["F0_then_"+name]=np.where(rule[:,None]>=0,before,p),np.where(rule>=0,rule,d)
    return prior
def summarize(h,y,tr,te,tests,pred):
    rows=[];parts=[];breakdown=[];sub=[];gates=[];rels=[];fallback=[]
    for source,ix in [("history",tr),("later",te)]:
        truth=y[ix];labels=h.subtype.values[ix]
        for name,(p,d) in pred[source].items():
            fam,pop,view,arch,cal=name.split("__")
            for group,take in tests[source].items():
                ok=take&(d>=0)
                if not ok.any():continue
                ident=dict(cohort=source,group=group,key=name,family=fam,pop=pop,view=view,arch=arch,cal=cal)
                t=truth[ok];a=p[ok];calls=d[ok]
                m,counts,mp,mt=stats(truth[take],p[take],d[take])
                rank=B.curve(t,ranking(a,arch)) if arch=="hard" else (m["AP"],m["partial"],m["low"])
                rows.append(dict(**ident,**m,route_AP=rank[0],route_low=rank[2]))
                if group in ["original","dated","enrolled","matched"]:
                    for metric,result in evaluate(m).items():
                        gates.append(dict(**ident,metric=metric,value=m[metric],passed=result))
                if group in ["original","original_sparse","dated","usable","extra","matched","sparse","well"]:
                    v=components(t,a,calls)
                    assert v["miss_gate"]+v["miss_conditional"]+v["miss_cut"]+v["TP"]==v["Ibc"]
                    breakdown.append(dict(**ident,**v))
                    cc=a[:,1]+a[:,2]
                    for stage,u,positive,prob in [("cc",np.ones(len(t),bool),t!=0,cc),
                           ("within",t!=0,t==2,divide(a[:,2],cc)),("final",np.ones(len(t),bool),t==2,a[:,2])]:
                        parts.append(dict(**ident,stage=stage,**binary(positive[u],prob[u])))
                    for k in np.flatnonzero(counts):
                        rels.append(dict(cohort=source,group=group,key=name,lower_edge=k/10,n=counts[k],
                            Ibc=int(mt[k]),predicted=mp[k]/counts[k],observed=mt[k]/counts[k]))
                if group in ["original","dated","usable","extra","matched","enrolled"]:
                    for typ in ["SN Ib","SN Ic","SN Ic-BL","SN Ib/c","SN Ibn","SN IIb"]:
                        j=take&(labels==typ)
                        if j.any():sub.append(dict(**ident,subtype=typ,n=sum(j),Ia=sum(j&(d==0)),II=sum(j&(d==1)),
                                                        Ibc=sum(j&(d==2)),abstained=sum(j&(d<0))))
    old=previous(h,te,pred["later"])
    for name,(p,d) in old.items():
        for group in ["enrolled","matched","extra","usable","extra_2025","extra_2026"]:
            j=tests["later"][group]
            if not (j&(d>=0)).any():continue
            m=B.assess(y[te][j],p[j],d[j])
            fallback.append(dict(group=group,key=name,**m,gates=sum(evaluate(m).values())))
    for k,data in [("metrics",rows),("stage_metrics",parts),("losses",breakdown),("subtypes",sub),
                   ("gates",gates),("reliability",rels),("fallback",fallback)]:
        pd.DataFrame(data).to_csv(R/(k+".csv"),index=False)
    print("Scored",len(rows),"cohort and policy combinations",flush=True)
    return pd.DataFrame(rows)
def paired(y,tr,te,tests,pred,df):
    rows=[];screen=[]
    for src,ix,gs in [("history",tr,["original","dated","original_sparse","original_matched"]),
                  ("later",te,["usable","matched","extra","extra_2025","extra_2026"])]:
        for g in gs:
            j=tests[src][g];t=y[ix][j]
            rng=np.random.default_rng(104004)
            cnt=np.ones((1001,len(t)),np.int16)
            for k in range(1,len(cnt)):cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
            for fam in FAMILIES:
                for view in ["blind","base"]:
                    pool=ctrl(fam,view)
                    soft=policy(fam,view=view)
                    pairs={"hierarchy":(pool,soft),"direct":(pool,policy(fam,"direct",view=view)),
                       "hard_gate":(soft,policy(fam,"hard",view=view)),
                       "architecture_only":(pool,policy(fam,"soft","temp",view=view)),
                       "calibration_only":(policy(fam,"soft","temp",view=view),soft),
                       "weights":(policy(fam,pop="original",view=view),soft)}
                    scores={}
                    for effect,(left,right) in pairs.items():
                        for name in [left,right]:
                            if name in scores:continue
                            p,d=pred[src][name]
                            p=p[j];d=d[j]
                            a=ranks(t,p[:,2],cnt)
                            rec=cnt[:,(d==2)&(t==2)].sum(1)/sum(t==2)
                            fp=cnt[:,(d==2)&(t!=2)].sum(1)/sum(t!=2)
                            loss=cnt@(-np.log(p[np.arange(len(t)),t].clip(1.e-12)))/len(t)
                            scores[name]=np.column_stack([a,rec,fp,loss])
                        diff=scores[right]-scores[left]
                        lo,hi=np.quantile(diff[1:],[.025,.975],axis=0)
                        for k,m in enumerate(["AP","low","recall","FPR","loss"]):
                            rows.append(dict(cohort=src,group=g,family=fam,view=view,contrast=effect,before=left,after=right,
                                       metric=m,delta=diff[0,k],lower=lo[k],upper=hi[k]))
            print("Paired",src,g,flush=True)
    ci=pd.DataFrame(rows)
    ci.to_csv(R/"paired.csv",index=False)
    ref=df[df.cohort=="history"].set_index(["group","key"])
    for fam in FAMILIES:
        diff=lambda g,k:ref.loc[(g,policy(fam)),k]-ref.loc[(g,ctrl(fam)),k]
        b=ref.loc[("original",policy(fam))]
        p=ci[(ci.group=="original")&(ci.family==fam)&(ci.view=="blind")&(ci.contrast=="hierarchy")].set_index("metric")
        checks={m:bool(p.loc[m,"delta"]>=.01 and p.loc[m,"lower"]>0) for m in ("AP","recall")}
        for group in ["original","dated","original_sparse"]:checks["low_"+group]=diff(group,"low")>=-.01
        checks.update(matched=diff("original_matched","AP")>=-.01,ECE=diff("original","ECE")<=.01,
                      loss=diff("original","loss")<=.025,balanced=diff("original","balanced")<=.025,
                      coverage=diff("original","coverage")>=0,FPR=b.FPR<=.04,precision=b.precision_083>=.7)
        screen.append(dict(family=fam,passed=all(checks.values()),**checks))
    pd.DataFrame(screen).to_csv(R/"screen.csv",index=False)
    print(pd.DataFrame(screen).to_string(index=False),flush=True)
if __name__=="__main__":
    h,y,tr,te,tests,pred=read_scores()
    frame=summarize(h,y,tr,te,tests,pred)
    paired(y,tr,te,tests,pred,frame)

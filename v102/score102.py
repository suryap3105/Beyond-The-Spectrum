"""Read fixed forecasts and compare feature groups using paired parents."""
from common102 import *
from score import groups
from numba import njit
from sklearn.metrics import average_precision_score
@njit(cache=True)
def bootstrap(pos,order,ends,counts):
    # Multiplicities in original order. Include tied scores as one threshold.
    result=np.empty((len(counts),2))
    for k in range(len(counts)):
        p=0
        for j in range(len(pos)):
            if pos[j]:p+=counts[k,j]
        stop=.02*(len(pos)-p)
        tp=fp=prior=low=ap=0.
        for z in range(len(order)):
            j=order[z]
            if pos[j]:tp+=counts[k,j]
            else:fp+=counts[k,j]
            if ends[z]:
                if tp>prior:ap+=(tp-prior)*tp/(tp+fp)
                if fp<=stop:low=tp
                prior=tp
        result[k,0]=ap/p
        result[k,1]=low/p
    return result
def ranks(y,p,counts):
    ix=np.argsort(-p,kind="stable")
    end=np.r_[np.diff(p[ix])!=0,True]
    a=bootstrap(y==2,ix,end,counts)
    assert np.allclose(a[0],np.array(B.curve(y,p))[[0,2]])
    assert np.isclose(a[0,0],average_precision_score(y==2,p))
    j=np.repeat(np.arange(len(y)),counts[1])
    assert np.allclose(a[1],np.array(B.curve(y[j],p[j]))[[0,2]])
    return a
def pair(y,scores,cohort,group,family):
    rng=np.random.default_rng(102324)
    cnt=np.ones((1001,len(y)),np.int16)
    for k in range(1,len(cnt)):
        cnt[k]=np.bincount(B.resample(rng,y,np.arange(len(y))),minlength=len(y))
    rank={k:ranks(y,p,cnt) for k,p in scores.items()}
    rows=[]
    for arm in scores:
        if arm=="base":continue
        i,j=(arm,"full") if arm.startswith("drop_") else ("base",arm)
        delta=rank[j]-rank[i]
        for m,metric in enumerate(["AP","low"]):
            a,b=np.quantile(delta[1:,m],[.025,.975])
            rows.append(dict(cohort=cohort,group=group,family=family,arm=arm,before=i,after=j,
                n=len(y),Ibc=sum(y==2),metric=metric,delta=delta[0,m],lower=a,upper=b))
    return rows
def compare():
    verify(R/"seal.json")
    h,x,y,te=data()
    tr,ref,f,w=split(h,y,te)
    h,y=B.join_labels(h,y,te)
    n=h.iloc[tr]
    train={"usable":np.ones(len(tr),bool),"extra":~n.prior_support.values,"matched":n.prior_support.values,
           "dense":n.dense.values,"host":n.has_host.values,"original":n.original.values,"new":n.new_dated.values}
    later=groups(h,y,te)
    later["no_host"]=later["usable"]&~h.iloc[te].has_host.values
    later["medium"]=later["usable"]&~later["dense"]&~later["short"]
    info=pd.read_csv(R/"arms.csv",float_precision="round_trip").set_index("key")
    allrows=[];history=[];support=[];paired=[];stress=[];confusion=[]
    controls=B.get_controls(h,te)
    with np.load(R/"predictions.npz",allow_pickle=False) as a,np.load(R/"stress.npz",allow_pickle=False) as challenges:
        assert np.array_equal(h.index[te],a["later"]) and np.array_equal(h.index[tr],a["train"])
        assert np.array_equal(h.index[te],challenges["ids"])
        for cohort,tests,j in [("history",train,tr),("later",later,te)]:
            for group,mask in tests.items():
                t=j[mask]
                for block in BLOCKS:
                    fields=json.loads((R/"features.json").read_text())[block]
                    v=np.isfinite(x[block][t])
                    for name,valid in zip(["any"]+fields,[v.any(1)]+list(v.T)):
                        support.append(dict(cohort=cohort,group=group,block=block,field=name,n=len(t),Ibc=sum(y[t]==2),
                                  measured=sum(valid),fraction=valid.mean(),Ibc_measured=sum(valid&(y[t]==2))))
        for key in info.index:
            fam,arm=key.split("__")
            oof=a[key+"__oof"]
            assert np.isfinite(oof).all() and np.allclose(oof.sum(1),1)
            for group,mask in train.items():
                truth=y[tr][mask]
                ap,part,low=B.curve(truth,oof[mask,2])
                history.append(dict(family=fam,arm=arm,group=group,n=len(truth),Ibc=sum(truth==2),AP=ap,partial=part,low=low))
            p=a[key+"__prob"]
            d=a[key+"__decision"]
            assert np.array_equal(d>=0,h.iloc[te].ok_gr) and np.array_equal(d,B.decisions(p,info.loc[key,"cut"]))
            controls[key]=(p,d)
        for fam in D["families"]:
            p,d=controls[fam+"__full"]
            for case in ["no_host","no_z","z_plus","z_minus","dust03","dust06"]:
                pp=challenges[fam+"__"+case+"__prob"]
                dd=challenges[fam+"__"+case+"__decision"]
                assert np.array_equal(dd>=0,d>=0)
                for group in ("usable","extra","matched","host","no_host"):
                    j=later[group]
                    if case=="no_host" and group=="no_host":assert np.allclose(pp[j],p[j])
                    base=B.metrics(y[te][j],p[j],d[j])
                    alt=B.metrics(y[te][j],pp[j],dd[j])
                    stress.append(dict(family=fam,group=group,scenario=case,flips=sum((dd[j]==2)!=(d[j]==2)),
                                mean_shift=np.mean(abs(pp[j,2]-p[j,2])),delta_AP=alt["AP"]-base["AP"],
                                delta_low=alt["low"]-base["low"],delta_loss=alt["loss"]-base["loss"],**alt))
        for key,(p,d) in controls.items():
            if key not in info.index and key not in ("F0","V10"):continue
            for group,j in later.items():
                if not (d[j]>=0).any():continue
                met=B.metrics(y[te][j],p[j],d[j])
                allrows.append(dict(key=key,group=group,**met))
                if group in ("usable","extra","matched","enrolled"):
                    for k in range(3):
                        for call in range(-1,3):
                            count=sum((y[te][j]==k)&(d[j]==call))
                            confusion.append(dict(key=key,group=group,truth=B.CL[k],call=(B.CL+["abstain"])[call],n=count))
        for name,rows in [("metrics",allrows),("history",history),("support",support),("sensitivity",stress),("confusion",confusion)]:
            pd.DataFrame(rows).to_csv(R/(name+".csv"),index=False)
        print("Point results saved",flush=True)
        for cohort,tests,j,suffix in [("history",train,tr,"__oof"),("later",later,te,"__prob")]:
            for group in ["usable","matched","extra"]:
                for fam in D["families"]:
                    take=tests[group]
                    scores={k.split("__")[1]:a[k+suffix][take,2] for k in info.index if k.startswith(fam+"__")}
                    paired.extend(pair(y[j][take],scores,cohort,group,fam))
                print("Paired",cohort,group,flush=True)
    df=pd.DataFrame(paired)
    df.to_csv(R/"paired.csv",index=False)
    rows=[]
    for arm,u in df.groupby("arm"):
        if arm.startswith("drop_"):continue
        hist=u[(u.cohort=="history")&(u.group=="usable")]
        extra=u[(u.cohort=="later")&u.group.isin(["usable","extra"])]
        ap=u[(u.metric=="AP")&(u.group=="usable")]
        assert (len(hist),len(extra),len(ap))==(4,8,4)
        histpass=bool((hist.delta>=0).all() and (hist[hist.metric=="AP"].delta>0).all())
        laterpass=bool((extra.delta>=0).all())
        strong=bool((ap.lower>0).all())
        rows.append(dict(arm=arm,history=histpass,later=laterpass,consistent=histpass and laterpass,
                   strong=histpass and laterpass and strong,min_history_AP=hist[hist.metric=="AP"].delta.min(),
                   min_later_AP=extra[extra.metric=="AP"].delta.min()))
    screen=pd.DataFrame(rows)
    screen.to_csv(R/"screen.csv",index=False)
    print(screen.to_string(index=False))
if __name__=="__main__":compare()

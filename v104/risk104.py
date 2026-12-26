"""Evaluate decisions, model variation and selective risk. All cutoffs remain frozen."""
from score104 import read_scores
from predict104 import policies,entropy
from variation104 import MAIN
from policy104 import *
def retention(t,p,d,keep):
    use=keep&(d>=0)
    calls=np.where(use,d,-1)
    scores=np.where(use[:,None],p,np.nan)
    m=B.assess(t,scores,calls)
    return dict(coverage=use.mean(),risk=(t[use]!=calls[use]).mean() if use.any() else np.nan,
            retained_Ibc_recall=m["TP"]/m["supported_Ibc"] if m["supported_Ibc"] else np.nan,
            lost_Ibc=sum((t==2)&~use),lost_TP=sum((t==2)&~use&(d==2)),**m)
def selective(h,y,tr,te,tests,pred):
    rows=[]
    for cohort,ix,gs in [("history",tr,["original","dated","original_sparse"]),("later",te,["enrolled","extra","matched"])]:
        for name,(p,d) in pred[cohort].items():
            fam,pop,view,arch,cal=name.split("__")
            if pop!="preserve" or view not in ["blind","base"] or (arch,cal) not in MAIN+[("hard","stage")]:continue
            sort=np.sort(p,axis=1)
            margin=sort[:,2]-sort[:,1]
            uncertain=entropy(p)
            for group in gs:
                j=tests[cohort][group]
                for measure,values,limits in [("entropy",uncertain,[1.,.9,.8,.7,.6,.5]),("margin",margin,[0.,.1,.2,.3,.4,.5])]:
                    for limit in limits:
                        u=values<=limit if measure=="entropy" else values>=limit
                        rows.append(dict(cohort=cohort,group=group,key=name,family=fam,view=view,arch=arch,measure=measure,
                            limit=limit,**retention(y[ix][j],p[j],d[j],u[j])))
    pd.DataFrame(rows).to_csv(R/"selective.csv",index=False)
def challenge(h,y,te,tests,pred):
    use=h.ok_gr.values[te]
    rows=[]
    with np.load(R/"challenges.npz",allow_pickle=False) as a:
        assert np.array_equal(a["ids"],h.index[te[use]])
        for fam in FAMILIES:
            for case in ["no_z","no_host","no_onset","z_up","z_down","dust03","dust06","thin"]:
                base=policy(fam,view="blind" if case=="thin" else "full")
                p,d=pred[base]
                now=a[fam+"_"+case+"_p"];calls=a[fam+"_"+case+"_d"]
                if case=="no_z":
                    blind=pred[policy(fam)]
                    assert np.allclose(now,blind[0][use]) and np.array_equal(calls,blind[1][use])
                if case=="no_host":
                    unchanged=~h.has_host.values[te[use]]
                    assert np.allclose(now[unchanged],p[use][unchanged])
                for group in ["usable","extra","matched","host","dense"]:
                    mask=tests[group][use]
                    t=y[te[use]][mask];x=p[use][mask];z=d[use][mask]
                    xp=now[mask];zp=calls[mask]
                    j=zp>=0
                    before=B.assess(t,x,z);after=B.assess(t,xp,zp)
                    ref=B.assess(t[j],x[j],z[j])
                    rows.append(dict(family=fam,group=group,baseline=base,scenario=case,lost_support=sum(~j),
                      decision_flips=sum(z[j]!=zp[j]),Ibc_flips=sum((z[j]==2)!=(zp[j]==2)),
                      mean_abs_shift=abs(x[j,2]-xp[j,2]).mean(),delta_AP_matched=after["AP"]-ref["AP"],
                      delta_recall=after["recall"]-before["recall"],delta_low_matched=after["low"]-ref["low"],**after))
    pd.DataFrame(rows).to_csv(R/"stress.csv",index=False)
def uncertainty(h,y,te,groups,pred):
    idx=h.ok_gr.values[te]
    ids=h.index[te[idx]]
    t=y[te[idx]]
    rows=[];keepers=[];per=[];draws=[];paired=[];summary=[]
    with np.load(R/"training_variation.npz",allow_pickle=False) as data,np.load(R/"flux.npz",allow_pickle=False) as noise:
        assert np.array_equal(ids,data["ids"]) and np.array_equal(ids,noise["ids"])
        for fam in FAMILIES:
            pools={k:data[fam+"_"+k] for k in ["parents","seeds"]}
            pools["flux"]=np.stack([noise[fam+str(k)] for k in range(24)])
            with np.load(R/("roles_"+fam+".npz"),allow_pickle=False) as roleset:
                assert np.array_equal(ids,roleset["ids"])
                for arch,cal in MAIN:
                    name=policy(fam,arch,cal)
                    p,d=pred[name]
                    ref=p[idx];base=d[idx]
                    cfg=policies()[name]
                    for mode in ["parents","seeds","flux","calibration","cutoff","joint"]:
                        if mode in pools:
                            raw=pools[mode]
                            pp,dd=infer(raw.reshape(-1,6),name,cfg)
                            v=pp[:,2].reshape(len(raw),-1)
                            j=dd.reshape(len(raw),-1)
                        else:
                            j=roleset[arch+"_"+mode+"_d"]
                            v=roleset[arch+"_"+mode+"_p"] if mode!="cutoff" else np.broadcast_to(ref[:,2],j.shape)
                        assert j.shape==v.shape and np.isfinite(v).all()
                        lo,hi=np.quantile(v,[.025,.975],axis=0)
                        agreement=(j==base).mean(0)
                        match=((j==2)==(base==2)).mean(0)
                        sd=v.std(0)
                        per.append(pd.DataFrame(dict(object_id=ids,key=name,source=mode,draws=len(v),p=ref[:,2],p_mean=v.mean(0),
                                 sd=sd,lower=lo,upper=hi,decision=base,agree=agreement,agree_Ibc=match)))
                        for group in ["usable","matched","extra"]:
                            q=groups[group][idx]
                            pos=q&(t==2)
                            rows.append(dict(family=fam,arch=arch,source=mode,group=group,n=sum(q),draws=len(j),
                                mean_sd=sd[q].mean(),p90_sd=np.quantile(sd[q],.9),Ibc_mean_sd=sd[pos].mean(),
                                any_flip=sum(agreement[q]<1.),mean_flip=1.-agreement[q].mean(),
                                Ibc_call_flip=1.-match[q].mean(),true_Ibc_call_flip=1.-match[pos].mean(),
                                unstable_at_80=sum(agreement[q]<.8),unstable_at_95=sum(agreement[q]<.95)))
                            for k in range(len(j)):
                                call=j[k,q]==2
                                ap,area,low=B.curve(t[q],v[k,q])
                                draws.append(dict(family=fam,arch=arch,source=mode,group=group,draw=k,AP=ap,low=low,
                                     TP=sum(call&(t[q]==2)),FP=sum(call&(t[q]!=2)),recall=sum(call&(t[q]==2))/sum(pos)))
                        for level in [.8,.95]:
                            sel=np.full(len(te),False)
                            sel[idx]=agreement>=level
                            for group in ["enrolled","extra"]:
                                q=groups[group]
                                keepers.append(dict(family=fam,arch=arch,source=mode,group=group,limit=level,
                                       **retention(y[te][q],p[q],d[q],sel[q])))
    frame=pd.DataFrame(draws)
    for (fam,g,mode),q in frame.groupby(["family","group","source"]):
        rec=q.set_index(["arch","draw"]).sort_index()
        for arch in ["soft","direct"]:
            for metric in ["AP","low","recall","TP","FP"]:
                delta=rec.loc[arch,metric]-rec.loc["flat",metric]
                paired.append(dict(family=fam,group=g,source=mode,arch=arch,metric=metric,n=len(delta),
                           median=delta.median(),lower=delta.quantile(.025),upper=delta.quantile(.975),positive=(delta>0).mean()))
    pd.concat(per,ignore_index=True).to_csv(R/"parent_uncertainty.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    for label,tab in [("variation",rows),("agreement",keepers),("draws",frame),("variation_paired",paired)]:
        pd.DataFrame(tab).to_csv(R/(label+".csv"),index=False)
    print(pd.DataFrame(rows).query("arch=='soft' and group=='usable'")[["family","source","mean_sd","mean_flip","Ibc_call_flip"]].round(4).to_string(index=False))
if __name__=="__main__":
    h,y,tr,te,tests,pred=read_scores()
    selective(h,y,tr,te,tests,pred)
    challenge(h,y,te,tests["later"],pred["later"])
    uncertainty(h,y,te,tests["later"],pred["later"])

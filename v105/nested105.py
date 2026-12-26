"""Nested historical selection. Does not read later outcomes or tune against the retrospective audit."""
from select105 import *
from score103 import stats
def full_summary(h,y,tr,f):
    mapping={};ids=[]
    for j in range(5):
        target=f"outer_{j:03}.npz"
        with np.load(CACHE/target) as a,np.load(F/target) as m:
            assert B.sha(CACHE/target)==m["bank_hash"].item()
            u=m["ids"]
            assert (f[u]==j).all()
            ids.extend(u)
            mapping[j]=a["scores"][:,:,:,-len(u):].copy(),m["pars"],h.Q_D.values[u]
    ix=np.array(ids)
    assert np.array_equal(np.sort(ix),np.sort(tr))
    groups=masks(h,ix)
    metric=np.empty((len(POL),len(SUB),len(METRICS)))
    for i in range(len(POL)):
        pp=[];dd=[]
        for a,par,q in mapping.values():
            p,d=apply(a,i,par[i],q);pp.append(p);dd.append(d)
        p=np.concatenate(pp);d=np.concatenate(dd)
        order=np.argsort(-np.nan_to_num(p[:,2],nan=-1))
        for k,u in enumerate(groups):metric[i,k]=summary(y[ix],p,d,order,u)
    rows=[]
    for k,label in enumerate(SUB):
        df=pd.DataFrame(metric[:,k],columns=METRICS)
        df["policy_id"]=np.arange(len(POL))
        df["group"]=label
        df["utility"]=utility(metric[:,k])
        df["eligible_numeric"]=qualify(metric[:,k])
        rows.append(df)
    pd.concat(rows).to_csv(DEV/"full_grid.csv",index=False)
    return metric
def nested(h,y,tr,f):
    rows=[];predictions=[];inner=[]
    for mode,n in [("outer",5),("boot",25)]:
        for k in range(n):
            label=f"{mode}_{k:03}.npz"
            with np.load(F/label,allow_pickle=False) as m,np.load(CACHE/label,allow_pickle=False) as a:
                assert B.sha(CACHE/label)==m["bank_hash"].item()
                ids=m["ids"];keep=h.original.values[ids]
                assert (f[ids]==k%5).all()
                assert not np.isin(ids,np.r_[a["training"],a["idx"][:-len(ids)]]).any()
                win,nq,best=choice(m["inner"][:,None,:])
                assert win==int(m["chosen"]) and nq==int(m["qualified"])
                ref=int(m["reference"])
                sel=m["inner"][win]
                score=m["metrics"][win,0];comp=m["metrics"][ref,0]
                row=dict(role=mode,k=k,outer=k%5,n_eligible=nq,policy_id=win,policy=code(win),control=code(ref),
                         inner_utility=utility(sel[None,:])[0],inner_best=best,inner_AP=sel[I["AP"]],inner_recall=sel[I["recall"]],
                         outer_qualified=qualify(score[None,:])[0],**dict(zip(METRICS,score)),
                         **{"control_"+a:b for a,b in zip(METRICS,comp)},**{"delta_"+a:b for a,b in zip(METRICS,score-comp)})
                rows.append(row)
                for name,i in [("test",win),("ctrl",ref)]:
                    p=m[name+"_p"];d=m[name+"_d"]
                    assert np.array_equal(np.isfinite(p).all(1),d>=0)
                    actual=stats(y[ids][keep],p[keep],d[keep])[0]
                    for field in METRICS[:17]:
                        assert np.isclose(m["metrics"][i,0,I[field]],actual[field],atol=1.e-10,equal_nan=True)
                    if mode=="outer":
                        pr=pd.DataFrame(p,columns=B.CL)
                        pr["object_id"]=h.index[ids];pr["decision"]=d;pr["policy"]=code(i)
                        pr["arm"]=name;pr["fold"]=k
                        predictions.append(pr)
                inner.append(m["inner"])
    df=pd.DataFrame(rows)
    df.to_csv(DEV/"selection.csv",index=False)
    np.savez_compressed(DEV/"inner.npz",scores=np.stack(inner))
    out=pd.concat(predictions)
    out.to_csv(DEV/"nested_forecasts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    feat={}
    results=[]
    for arm in ["test","ctrl"]:
        b=out[out.arm==arm].set_index("object_id").loc[h.index[tr]]
        assert np.array_equal(b.fold,f[tr]) and len(b)==len(tr)
        p,d=b[B.CL].values,b.decision.to_numpy(int)
        feat[arm]=p,d
        for g,j in zip(SUB,masks(h,tr)):
            results.append(dict(arm=arm,group=g,**stats(y[tr][j],p[j],d[j])[0]))
    pd.DataFrame(results).to_csv(DEV/"nested_metrics.csv",index=False)
    intervals=[]
    for name,g in [("original",h.original.values[tr]),("matched",h.original.values[tr]&h.prior_support.values[tr]),
                   ("sparse",h.original.values[tr]&~h.Q_D.values[tr])]:
        rng=np.random.default_rng(105430)
        ids=np.flatnonzero(g)
        diff=[]
        for j in range(1001):
            u=ids if j==0 else B.resample(rng,y[tr],ids)
            z=[]
            for p,d in [feat["test"],feat["ctrl"]]:
                order=np.argsort(-np.nan_to_num(p[u,2],nan=-1))
                z.append(summary(y[tr[u]],p[u],d[u],order,np.ones(len(u),bool)))
            diff.append(z[0]-z[1])
        delta=np.asarray(diff)
        for k,key in enumerate(METRICS):
            a=delta[1:,k];a=a[np.isfinite(a)]
            if len(a):
                intervals.append(dict(group=name,metric=key,delta=delta[0,k],draws=len(a),lower=np.quantile(a,.025),upper=np.quantile(a,.975)))
    ci=pd.DataFrame(intervals)
    ci.to_csv(DEV/"nested_intervals.csv",index=False)
    boot=df.query("role=='boot'")
    records=[]
    for m in METRICS:
        v=boot["delta_"+m].dropna()
        if len(v):
            records.append(dict(metric=m,draws=len(v),median=v.median(),lower=v.quantile(.025),upper=v.quantile(.975),positive=(v>0).mean()))
    pd.DataFrame(records).to_csv(DEV/"refit_ranges.csv",index=False)
    return df,pd.DataFrame(results),ci
def final_roles(h,y,tr,te,f,ids):
    from confirm105 import full_data
    bank=full_data(h,tr,te)
    ca=tr[f[tr]<2];th=tr[f[tr]>=2]
    valid=te[h.ok_gr.values[te]]
    assert not np.isin(ca,th).any() and (y[te]<0).all()
    trainpos=np.searchsorted(tr,ca);cutpos=np.searchsorted(tr,th)
    metadata={};probs=[];calls=[]
    for i in ids:
        fi,pi,route,arch,cal,source,rule,ret=POL[i]
        raw=bank[fi,pi,route]
        c=h.original.values[ca] if source else np.ones(len(ca),bool)
        t=h.original.values[th] if source else np.ones(len(th),bool)
        w=fitcal(raw[trainpos],y[ca],c,arch,cal)
        pc=predict(raw[cutpos],arch,cal,w)
        lim,back=fitcut(pc,y[th],h.Q_D.values[th],t,arch)
        params=np.r_[w,lim[rule]]
        new,d=apply(bank[:,:,:,len(tr):],i,params,h.Q_D.values[valid])
        p=np.full((len(te),3),np.nan);dec=np.full(len(te),-1,int)
        p[h.ok_gr.values[te]]=new;dec[h.ok_gr.values[te]]=d
        metadata[code(i)]=dict(policy_id=int(i),parameters=params.tolist(),borrow=back.tolist() if rule else [False,False],
                                n_cal=int(sum(c)),n_threshold=int(sum(t)))
        probs.append(p);calls.append(dec)
    (DEV/"parameters.json").write_text(json.dumps(metadata,indent=1,allow_nan=False))
    np.savez_compressed(DEV/"forecasts.npz",ids=h.index[te].to_numpy(str),keys=np.array(list(metadata)),p=np.stack(probs),d=np.stack(calls))
def run():
    locked(R/"plan.json")
    h,x,y,tr,te,f,side=layout()
    frame,obs,ci=nested(h,y,tr,f)
    grid=full_summary(h,y,tr,f)
    win,n,best=choice(grid)
    ctrl=reference(POL[win][0])
    v=obs[obs.group=="original"].set_index("arm")
    a=v.loc["test"];b=v.loc["ctrl"]
    orig=ci[ci.group=="original"].set_index("metric")
    matched=ci[ci.group=="matched"].set_index("metric")
    gates={k:bool(np.isfinite(a[k]) and s*(a[k]-lim)>=0) for k,(lim,s) in GATES.items()}
    checks={"AP_improved":bool(orig.loc["AP","delta"]>=.01 and orig.loc["AP","lower"]>0),
       "recall_improved":bool(orig.loc["recall","delta"]>=.01 and orig.loc["recall","lower"]>0),
       "matched_AP":bool(matched.loc["AP","delta"]>=-.01),"low":bool(a.low>=b.low-.01),
       "ECE":bool(a.ECE<=b.ECE+.01),"loss":bool(a.loss<=b.loss+.025),"balanced":bool(a.balanced<=b.balanced+.025),
       "coverage":bool(a.coverage>=b.coverage and a.coverage==1 and a.supported_Ibc==a.Ibc)}
    result=dict(full_budget_policies=len(POL),numeric_eligible=n,diagnostic=code(win),diagnostic_id=win,control=code(ctrl),
         diagnostic_utility=float(utility(grid[:,0])[win]),inner_eligible_folds=int(sum(frame.query("role=='outer'").n_eligible>0)),
         outer_numeric=gates,paired=checks,advance=bool(n>0 and all(checks.values()) and all(gates.values())),
         qualified=False,independent_Ibc=0)
    follow=set(frame.query("role=='outer'").policy_id.tolist())|{win,ctrl,reference(0),reference(1)}
    for fi,arch in product(range(2),range(4)):
        follow.add(POL.index((fi,2,0,arch,1 if arch==0 else 2,0,0,0)))
    follow.update(np.flatnonzero(qualify(grid[:,0])).tolist())
    (DEV/"selection.json").write_text(json.dumps(result,indent=2))
    final_roles(h,y,tr,te,f,sorted(follow))
    print(json.dumps(result,indent=1),flush=True)
if __name__=="__main__":run()

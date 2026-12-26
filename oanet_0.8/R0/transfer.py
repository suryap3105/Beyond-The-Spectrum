"""A tied block contributes precision at its end once per positive in it."""
from core import *

def at_positives(y,s,w):
    j=np.argsort(-s,kind="stable")
    p=np.flatnonzero(y)
    last=np.searchsorted(-s[j],-s[p],side="right")-1
    total=np.cumsum(w[:,j],axis=1)[:,last]
    tp=np.cumsum(w[:,j]*y[j],axis=1)[:,last]
    return np.divide(tp,total,out=np.full_like(tp,np.nan,dtype=float),where=total>0)

def pair(t,w):
    y=t.y.to_numpy(int)
    z=w[:,y==1]
    n=z.sum(axis=1,keepdims=True)
    a,b=(at_positives(y,t[k].to_numpy(),w) for k in ("final_raw","baseline_raw"))
    with np.errstate(invalid="ignore",divide="ignore"):
        ca=np.nan_to_num(a)*z/n; cb=np.nan_to_num(b)*z/n
        delta=(a-b)/n
    good=(n[:,0]>0)&(n[:,0]<w.sum(1))
    for arr in (ca,cb,delta):arr[~good]=np.nan
    return ca,cb,delta

def counts_at(t,arm,s):
    scores=t[arm]
    ix=scores.ge(s)
    n=int(ix.sum()); k=int(t.y[ix].sum())
    return {"raw":s,"rank_first":int(scores.gt(s).sum())+1,"rank_last":n,"positives_at_or_above":k,"precision":rate(k,n)}

def bootstrap(t,scope):
    # All parents sorted once. Each tied block has a common end rank.
    pos=t[t.y.eq(1)]
    match=t.unmatched_exact.to_numpy(bool)
    keep=pos.unmatched_exact.to_numpy(bool)
    mask=match|t.y.to_numpy(bool)
    data={}
    def record(key,v):data.setdefault(key,[]).append(v)
    for w in weights(len(t),C["seed"],C["draws"]):
        a,b,individual=pair(t,w)
        delta=a-b
        record("augmented",a.sum(1));record("Villar",b.sum(1))
        record("gain",delta.sum(1))
        record("individual",individual)
        record("mass",delta)
        if scope!="full":continue
        # Keep the same bootstrap weights for all nested populations.
        ma,mb,_=pair(t[match],w[:,match])
        ga,gb,_=pair(t[mask],w[:,mask])
        matched=(ma-mb).sum(1)
        kept=delta[:,keep].sum(1)
        omitted=delta[:,~keep].sum(1)
        np_all=w[:,t.y.eq(1).to_numpy()].sum(1)
        np_sel=w[:,(match&t.y.eq(1).to_numpy())].sum(1)
        with np.errstate(divide="ignore",invalid="ignore"):
            renorm=kept*np_all/np_sel
            controls_first=(ga-gb)[:,keep].sum(1)*np_all/np_sel
        record("removed_positive_mass",-omitted)
        record("renormalization",renorm-kept)
        record("ranking_change",matched-renorm)
        record("controls_removed_first",controls_first-renorm)
        record("remaining_positives_removed",matched-controls_first)
        record("matched_minus_full",matched-delta.sum(1))
        record("matched_nested",matched)
    d={k:np.concatenate(items) for k,items in data.items()}
    if scope=="full":
        np.testing.assert_allclose(d["removed_positive_mass"]+d["renormalization"]+d["ranking_change"],d["matched_minus_full"],atol=1e-12)
        np.testing.assert_allclose(d["controls_removed_first"]+d["remaining_positives_removed"],d["ranking_change"],atol=1e-12)
    return d

def leverage(t):
    # Delete one object, without refitting or changing any other score.
    y=t.y.to_numpy(int)
    pos=y.astype(bool)
    total=y.sum()-y
    measured=[]
    for k in ("final_raw","baseline_raw"):
        v=t[k].to_numpy()
        # rows = candidate removals, columns = queried positive thresholds
        above=v[:,None]>=v[pos][None,:]
        hits=above[pos].sum(0)-above*y[:,None]
        n=above.sum(0)-above
        p=np.divide(hits,n,out=np.zeros(hits.shape,float),where=n!=0)
        idx=np.flatnonzero(pos)
        p[idx,np.arange(len(idx))]=0
        measured.append(p.sum(1)/total)
    return measured[0]-measured[1]

def compare(t,out):
    full=t[t.fold.isin(C["years"])].sort_index()
    matched=full[full.unmatched_exact]
    history=pd.read_csv(I["prior_AP"])
    rows=[];decomp=[];strata=[];objects=[]
    for label,g in (("full",full),("matched",matched)):
        d=bootstrap(g,label)
        n=len(g);p=int(g.y.sum())
        pos=g[g.y.eq(1)].copy()
        info=dict(scope=label,N=n,Ibc=p)
        for key,v in d.items():
            if v.ndim!=1:continue
            a=interval(v)
            if key in ("augmented","Villar","gain"):
                saved={"augmented":"final","Villar":"baseline","gain":"paired"}[key]
                group="primary" if label=="full" else "matched"
                r=history[history.scope.eq(group)&history.arm.eq(saved)].iloc[0]
                np.testing.assert_allclose([a[k] for k in ("value","low","high")],[r.value,r.low,r.high],atol=1e-12,rtol=0)
                rows.append(dict(**info,arm=key,**a))
            else:
                decomp.append(dict(**info,matched_N=len(matched),matched_Ibc=int(matched.y.sum()),term=key,**a))
        for k in ("unmatched_exact","fold","support","type"):
            for name,sel in g.groupby(k):
                m=pos[k].eq(name).to_numpy()
                strata.append(dict(**info,group=k,level=name,parents=len(sel),positives=int(m.sum()),fragile=m.sum()<5,
                    **interval(d["mass"][:,m].sum(1))))
        for j,r in enumerate(pos.itertuples()):
            a=interval(d["individual"][:,j])
            require(abs(a["value"]-d["mass"][0,j])<1e-12,"Individual attribution")
            obj=dict(**info,parent=r.Index,oid=r.oid,year=r.fold,subtype=r.type,support=r.support,eligible=r.unmatched_exact,
                 prior_role=r.model_screen,near=r.near_record,registry=r.registry_screen,**a)
            for k,arm in [("final_raw","aug"),("baseline_raw","villar")]:
                obj.update({arm+"_"+field:val for field,val in counts_at(g,k,g.at[r.Index,k]).items()})
            objects.append(obj)
    params=pd.DataFrame(objects)
    dest=params[params.scope.eq("matched")].set_index("parent")
    for name in ("value","low","high","valid"):
        params["matched_"+name]=params.parent.map(dest[name])
    save(out,"positive_contributions",params)
    examples=[]
    for _,sub in params.groupby("scope",sort=False):
        for sign,tag in [(1,"positive"),(-1,"negative")]:
            ranked=sub[sub.value.mul(sign).gt(0)].sort_values(["value","parent"],ascending=[sign<0,True])
            examples.append(ranked.head(C["top_examples_per_direction"]).assign(direction=tag))
    save(out,"driver_examples",pd.concat(examples))
    save(out,"AP",rows);save(out,"AP_bridge",decomp);save(out,"group_contributions",strata)
    z=full[["oid","fold","family","type","support","y","unmatched_exact","model_screen","near_record","registry_screen"]].copy()
    z["gain_without_parent"]=leverage(full)
    z["full_gain_minus_deletion"]=rows[2]["value"]-z.gain_without_parent
    z["N_after"]=len(full)-1;z["Ibc_after"]=int(full.y.sum())-z.y
    z["absolute_influence"]=z.full_gain_minus_deletion.abs()
    save(out,"full_leverage",z.reset_index().sort_values(["absolute_influence","parent"],ascending=[False,True]))

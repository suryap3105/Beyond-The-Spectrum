"""Compact tail comparisons. Inputs are features and honest scores, never outcomes at inference."""
from common7 import *
from scipy.optimize import minimize

def predictors(a,h,b):
    x=pd.DataFrame(index=a.index)
    x["H"]=h
    x["B"]=b
    x["delta"]=b-h
    x["colour"]=a.color.where(a.pairs.ge(1)&a.err.le(.25))
    x["error"]=a.err.where(a.pairs.ge(1))
    x["evolution"]=a.dc_rate.where(a.precise.ge(2)&a.rate.eq(1))
    x["decline"]=a.r_dm15
    x["fade_rate"]=a.r_fade_rate.where(a.r_fade_t.ge(2)&a.r_n.ge(2))
    bracket=a.r_n.ge(3)&a.r_rise_t.ge(2)&a.r_fade_t.ge(2)
    x["phase_bracket"]=bracket.astype(float)
    x["pre_peak"]=np.log1p(a.r_rise_t.where(bracket))
    x["post_peak"]=np.log1p(a.r_fade_t.where(bracket))
    x["asymmetry"]=(a.r_fade_rate+a.r_rise_rate).where(bracket)
    x["colour_by_asymmetry"]=x.colour*x.asymmetry
    x["phase_sd"]=a.peak_sd
    x["nights"]=np.log1p(a.nights)
    x["span"]=np.log1p(a.span)
    x["colour_supported"]=x.colour.notna().astype(float)
    x["evolution_supported"]=x.evolution.notna().astype(float)
    x["decline_supported"]=x.decline.notna().astype(float)
    x["colour_by_decline"]=x.colour*x.decline
    x["evolution_by_fade"]=x.evolution*x.fade_rate
    x["delta_by_colour_support"]=x.delta*x.colour_supported
    x["delta_by_phase"]=x.delta/(1+x.phase_sd)
    return x
def matrix(x,model):
    v=(x[model["columns"]].to_numpy()-np.array(model["centre"]))/np.array(model["scale"])
    # Missing has no physical value. Only observed terms contribute to the offset.
    return np.where(np.isfinite(v),v.clip(-3,3),0.)
def train(x,y,supported,arm):
    assert arm in ("C","D")
    fields=list(x)
    v=x.loc[supported]
    m=dict(arm=arm,columns=fields,centre=v.mean().fillna(0).tolist(),
           scale=v.std(ddof=0).fillna(1).clip(lower=.04).tolist())
    a=matrix(x,m)
    h=x.H.to_numpy()
    b=x.B.to_numpy()
    base=h if arm=="C" else b
    lo=np.quantile(base[supported],.75)
    high=np.quantile(base[supported],.96)
    # C emphasizes H near misses. D emphasizes the upper tail of the candidate.
    pos=np.flatnonzero(y & supported)
    neg=np.flatnonzero(~y & supported & (base>=np.quantile(base[supported],.85)))
    if not len(pos) or not len(neg):
        return dict(m,coef=[0.]*len(fields),pivot=0.,lower=lo,high=high,pairs=0)
    i,j=np.repeat(pos,len(neg)),np.tile(neg,len(pos))
    delta=a[i]-a[j]
    if arm=="C":
        w=np.where((h[i]>=lo)&(h[i]<high),4.,1.)*np.where(h[j]>=high,2.,1.)
    else:
        w=np.where(b[i]>=lo,3.,1.)*np.where(b[j]>=high,4.,1.)
    w=w*len(pos)/w.sum()
    prior=(base[i]-base[j]).clip(-5,5)
    def obj(t):
        margin=prior+delta@t
        return np.dot(w,np.logaddexp(0,-margin))+2.*(t@t),4*t-delta.T@(w*expit(-margin))
    res=minimize(obj,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B")
    if not res.success:raise ValueError(res.message)
    lin=a@res.x
    pivot=np.median(lin[neg]) if arm=="C" else np.median(lin[pos])
    return dict(m,coef=res.x.tolist(),pivot=float(pivot),lower=float(lo),high=float(high),
                pairs=len(i),positives=len(pos),negatives=len(neg))

def apply(x,usable,m):
    base=x.H.to_numpy() if m["arm"]=="C" else x.B.to_numpy()
    offset=matrix(x,m)@np.array(m["coef"])-m["pivot"]
    offset=offset.clip(0,1.5) if m["arm"]=="C" else offset.clip(-1.5,0)
    return base+np.where(usable & (base>=m["lower"]),offset,0.)
def model_input_groups():
    from offsets7 import components
    grouped={}
    bank=[]
    for seed,k,j,tr,te,h,c,inside,params,usable in components(nested=True):
        key=(k,j)
        if key not in grouped:
            grouped[key]=dict(train=tr,test=te,H=h,B=np.zeros(len(te)),nested=np.zeros(len(tr)),usable=usable)
        r=grouped[key]
        assert np.array_equal(tr,r["train"]) and np.array_equal(te,r["test"])
        r["B"]+=(h+.5*c.sum(1).clip(-3,3))/20
        r["nested"]+=inside/20
        if j==4:
            mu,sd,coef=params
            bank.append(dict(seed=int(seed),rotation=k,mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist()))
    return grouped,bank
def run():
    check(O/"temporal_lock.json")
    p,neg,_=populations()
    base=means().loc[p.index]
    a=features().loc[p.index]
    roles=read(V/"roles.csv")
    yt=roles.loc[p.index[p.role.eq("crossfit")],"truth"].eq("Ibc")
    rot=read(B/"external_rotations.csv").rotation.reindex(p.index)
    single=pd.read_csv(B/"single_rotation_scores.csv.gz").groupby("oid").mean(numeric_only=True)
    ext=p.role.eq("external").values
    obs=(a.sn3.ge(2)&a.nights.ge(2)&base.A.gt(-12)).values
    seal("fit_lock",[O/"temporal_lock.json",W/"model7.py",W/"evaluate7.py",W/"offsets7.py",W/"bands7.py"])
    grouped,bank=model_input_groups()
    score=np.zeros((len(p),4))
    one=np.zeros_like(score)
    records=[];fits=[];seen=np.zeros(len(p),int)
    for (k,j),d in grouped.items():
        tr,te=d["train"],d["test"]
        assert (p.role.iloc[tr]=="crossfit").all() and p.fold.iloc[tr].eq(k).all()
        assert not set(tr)&set(te)
        assert j==4 or (p.outer.iloc[tr]!=j).all()
        trainx=predictors(a.iloc[tr],base.A.values[tr],d["nested"])
        testx=predictors(a.iloc[te],d["H"],d["B"])
        y=yt.loc[trainx.index].values
        scores=[d["H"],d["B"]]
        for arm in ("C","D"):
            m=train(trainx,y,obs[tr],arm)
            scores.append(apply(testx,d["usable"],m))
            fits.append(dict(rotation=k,block=j,**m))
        values=np.stack(scores,axis=1)
        # Aggregate *offsets* so a zero adjustment is exactly zero, including abstentions.
        pieces=values.copy()
        pieces[:,2:]-=values[:,:2]
        score[te]+=pieces*np.where(ext[te],.2,1.)[:,None]
        take=~ext[te]|(rot.values[te]==k)
        one[te[take]]=values[take]
        seen[te]+=1
        records.append(dict(rotation=k,block=j,n_train=len(tr),n_test=len(te),n_pos=sum(y),
           training_ids=" ".join(p.index[tr]),test_ids=" ".join(p.index[te])))
    assert np.array_equal(seen,np.where(ext,5,1))
    np.testing.assert_allclose(score[:,:2],base.values,atol=1e-7)
    np.testing.assert_allclose(one[ext,:2],single.loc[p.index[ext],["H","half_balanced"]],atol=1e-7)
    score[:,:2]=base.values
    score[:,2:]+=base.values
    assert np.all(score[:,2]>=score[:,0]) and np.all(score[:,3]<=score[:,1])
    assert len(fits)==50 and len(bank)==100 and np.isfinite(score).all()
    z=pd.DataFrame(score,index=p.index,columns=list("ABCD"))
    save(z.reset_index(),"scores.csv")
    save(pd.DataFrame(one[ext],index=p.index[ext],columns=list("ABCD")).reset_index(),"single_rotation.csv")
    save(records,"partitions.csv")
    note(json.dumps(fits,allow_nan=False),"models.json")
    note(json.dumps(bank,allow_nan=False),"B_fits.json")
    cuts={m:{b:float(threshold(z.loc[neg,m].values,b)) for b in CAP} for m in z}
    note(json.dumps(cuts,indent=2),"cuts.json")
    seal("prediction_lock",[W/"model7.py",W/"offsets7.py",W/"evaluate7.py",O/"fit_lock.json",
        O/"scores.csv",O/"single_rotation.csv",O/"models.json",O/"B_fits.json",O/"partitions.csv",O/"cuts.json"])
if __name__=="__main__":run()

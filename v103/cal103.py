"""Calibration and policy fitting. Each outer parent is excluded from all three fitting roles."""
from core103 import *
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp

CAL=["raw","temperature","local","partial"]
METHODS=["pool","split"]
CUTS=["shared","guarded"]
def key(fam,pop="preserve",view="blind",route="pool",cal="temperature",cut="shared",roles="dated"):
    return "__".join([fam,pop,view,route,cal,cut,roles])
def candidate(fam,view="blind"):
    return key(fam,view=view,route="split",cal="partial",cut="guarded")
def fitcal(p,y,q,method):
    if method=="raw":return {}
    scalar=float(B.temperature(y,p))
    if method=="temperature":return dict(temperature=scalar)
    if method=="local":
        values=[];back=[]
        for b in (0,1):
            j=q==b
            ok=bool(min(np.bincount(y[j],minlength=3))>=5)
            values.append(float(B.temperature(y[j],p[j])) if ok else scalar)
            back.append(not ok)
        return dict(temperatures=values,shared=scalar,pooled=back)
    if method!="partial":raise ValueError(method)
    # Shared log-probability scale and offsets with shrunk sparse and well deviations.
    # The two non-reference offsets act on II and Ibc relative to Ia.
    log=np.log(p.clip(1e-12))
    design=np.column_stack([np.ones(len(y)),~q,q]).astype(float)
    penalty=np.array([[2.,2.,2.],[20.,20.,20.],[20.,20.,20.]])
    center=np.zeros((3,3))
    center[0,0]=1.
    def fun(theta):
        v=theta.reshape(3,3)
        pars=design@v
        logits=log*pars[:,0,None]
        logits[:,1:]+=pars[:,1:]
        diff=v-center
        ll=(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]).sum()+.5*(diff**2*penalty).sum()
        res=softmax(logits,axis=1)
        res[np.arange(len(y)),y]-=1.
        grad=design.T@np.column_stack([(log*res).sum(1),res[:,1:]])+penalty*diff
        return ll,grad.ravel()
    start=center.copy()
    start[0,0]=1/scalar
    bounds=[(.4,2.5),(-5,5),(-5,5)]+[(-.35,.35),(-3,3),(-3,3)]*2
    opt=minimize(fun,start.ravel(),method="L-BFGS-B",bounds=bounds,jac=True,options={"maxiter":150,"ftol":1.e-11})
    if not opt.success:raise RuntimeError(str(opt.message))
    return dict(theta=opt.x.reshape(3,3).tolist())

def applycal(p,q,method,pars):
    if method=="raw":return p.copy()
    if method=="temperature":return B.calibrated(p,pars["temperature"])
    log=np.log(p.clip(1e-12))
    if method=="local":return softmax(log/np.array(pars["temperatures"])[q.astype(int),None],axis=1)
    if method!="partial":raise ValueError(method)
    theta=np.asarray(pars["theta"])
    v=theta[0]+theta[1+q.astype(int)]
    logits=log*v[:,0,None]
    logits[:,1:]+=v[:,1:]
    return softmax(logits,axis=1)

def thresholds(p,y,q):
    main=float(B.cutoff(y,p[:,2]))
    local=[]
    back=[]
    for b in (0,1):
        j=q==b
        enough=sum(y[j]==2)>=10 and sum(y[j]!=2)>=100
        back.append(not bool(enough))
        local.append(float(B.cutoff(y[j],p[j,2])) if enough else main)
    return {"shared":[main,main],"guarded":local,"borrow":back}
def decide(p,q,cut):
    return B.decisions(p,np.asarray(cut)[q.astype(int)])
def roles(f,k):
    other=[a for a in range(5) if a!=k]
    ca=np.isin(f,other[:2])
    th=np.isin(f,other[2:])
    assert not (ca&th).any() and np.array_equal(ca|th,f!=k)
    return ca,th
def raw_data(item,h,tr,te):
    with np.load(RAW/(sname(*item)+".npz"),allow_pickle=False) as saved:
        assert np.array_equal(saved["train"],h.index[tr]) and np.array_equal(saved["targets"],h.index[te])
        return {k:saved[k] for k in ["oof","inner","later"]}
def main():
    h,x,y,tr,te,f=roster()
    q=h.Q_D.to_numpy(bool)
    ok=h.ok_gr.to_numpy(bool)
    z=h.redshift.gt(0).to_numpy()
    original=h.original.values
    ix=np.r_[tr,te]
    pmap={};dmap={};configs={};log=[];arms=[]
    for item in tasks():
        fam,pop,view=item
        saved=raw_data(item,h,tr,te)
        choice=np.ones(len(h),bool) if view=="blind" else z
        origin=["dated","original"] if pop=="preserve" and view in ("blind","base") else ["dated"]
        for b,route in enumerate(METHODS):
            for source in origin:
                take=choice[tr]&(original[tr] if source=="original" else True)
                for method in CAL:
                    for cut in CUTS:
                        name=key(*item,route,method,cut,source)
                        arms.append(dict(key=name,family=fam,population=pop,view=view,route=route,cal=method,cut=cut,roles=source))
                        if view=="blind":
                            pmap[name]=np.full((len(ix),3),np.nan)
                            dmap[name]=np.full(len(ix),-1,np.int8)
                        else:
                            blind=key(fam,pop,"blind",route,method,cut,source)
                            pmap[name]=pmap[blind].copy()
                            dmap[name]=dmap[blind].copy()
                    for k in [0,1,2,3,4,-1]:
                        c,t=roles(f[tr],k)
                        c&=take;t&=take
                        a=saved["inner"][k,b] if k>=0 else saved["oof"][b]
                        if k>=0:
                            j=np.flatnonzero((f[tr]==k)&choice[tr])
                            raw=saved["oof"][b,j]
                        else:
                            keep=ok[te]&choice[te]
                            j=np.flatnonzero(keep)+len(tr)
                            raw=saved["later"][b,keep]
                        ca,th=tr[c],tr[t]
                        assert np.isfinite(a[c|t]).all() and k not in f[ca] and k not in f[th]
                        params=fitcal(a[c],y[ca],q[ca],method)
                        cutoffs=thresholds(applycal(a[t],q[th],method,params),y[th],q[th])
                        post=applycal(raw,q[ix[j]],method,params)
                        for cut in CUTS:
                            name=key(*item,route,method,cut,source)
                            values=cutoffs[cut]
                            pmap[name][j]=post
                            dmap[name][j]=decide(post,q[ix[j]],values)
                            row=dict(key=name,outer=k,n_cal=len(ca),n_cut=len(th),cal_Ibc=int(sum(y[ca]==2)),cut_Ibc=int(sum(y[th]==2)),
                                 sparse_cal_Ibc=int(sum((y[ca]==2)&~q[ca])),sparse_cut_Ibc=int(sum((y[th]==2)&~q[th])),
                                 t_sparse=values[0],t_well=values[1],borrow_sparse=cut=="guarded" and cutoffs["borrow"][0],
                                 borrow_well=cut=="guarded" and cutoffs["borrow"][1],parameters=json.dumps(params))
                            log.append(row)
                            if k==-1:configs[name]=dict(params=params,cut=values)
        print("Policies",sname(*item),len(pmap),flush=True)
    for name,p in pmap.items():
        assert np.array_equal(ok[ix],dmap[name]>=0) and np.isfinite(p[ok[ix]]).all()
        assert np.allclose(p[ok[ix]].sum(1),1) and np.isnan(p[~ok[ix]]).all()
    assert len(pmap)==len(arms)==len(configs) and np.all(y[te]<0)
    pd.DataFrame(arms).to_csv(R/"arms.csv",index=False)
    pd.DataFrame(log).to_csv(R/"calibration_fits.csv",index=False)
    (R/"policies.json").write_text(json.dumps(configs,indent=1,allow_nan=False))
    np.savez_compressed(R/"forecast.npz",ids=h.index[ix].to_numpy(str),keys=np.array(list(pmap)),
                        p=np.stack(list(pmap.values())),d=np.stack(list(dmap.values())))
if __name__=="__main__":main()

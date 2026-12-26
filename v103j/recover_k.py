"""Out-of-night validation on real dense histories. No labels in choice or fitting."""
from measure_k import *
from scipy.stats import spearmanr
def predict(d,e):
    x=d[d[:,0]<=d[0,0]+20]
    q=V.pairs(x,e);c=q[q[:,2]<=.15]
    if len(c)<2:return None
    # Earliest acceptable pair, then first measured color >= 5 days later.
    candidates=c[(c[:,0]-c[0,0]>=5)&(c[:,0]-c[0,0]<=14)]
    if not len(candidates):return None
    a,b=c[0],candidates[0];gap=b[0]-a[0]
    y=(b[1]-a[1])/gap;err=np.hypot(a[2],b[2])/gap
    mask=~np.isin(np.floor(x[:,0]),[a[3],b[3]])
    d=x[mask];assert not set(np.floor(d[:,0]))&{a[3],b[3]}
    # Time and band only. Alternate between earliest and latest samples by band within the proxy window.
    by=[list(np.flatnonzero(d[:,1]==j)) for j in [0,1]]
    sel=[]
    while len(sel)<7 and any(by):
        for v in by:
            if v and len(sel)<7:sel.append(v.pop(0 if len(sel)%4<2 else -1))
    obs=d[sorted(sel)]
    model=joint(obs,e) if len(obs)>0 else {}
    pred=model.get('j_rate',np.nan);s=model.get('j_err',np.nan)
    return dict(days=gap,target=y,measured_err=err,n=len(obs),estimate=pred,sigma=s,shrunk=pred*.03**2/(.03**2+s**2))
def run():
    h,y,sp,_,_,_=setup();v=joblib.load(J/'views.joblib');rows=[]
    for i,o in enumerate(h.index):
        if sp[i]:continue
        r=predict(v[o]['dense'],h.at[o,'MWEBV'])
        if r is not None:rows.append(dict(oid=o,truth=h.at[o,'truth'],**r))
    a=table(rows,'held_nights');checks=[];rng=np.random.default_rng(431)
    for k,g in [('all',a),*list(a.groupby('truth'))]:
        x=g.dropna(subset=['estimate'])
        for kind,sub in [('any',x),('precision',x[x.sigma<=.015])]:
            if len(sub)<2:continue
            e=(sub.target-sub.estimate).to_numpy()
            z=(sub.target-sub.shrunk).to_numpy()
            r=(sub.target.abs().to_numpy()-np.abs(z))
            lo,hi=np.quantile(rng.choice(r,(2000,len(r))).mean(axis=1),[.025,.975])
            checks.append(dict(group=k,sub=kind,eligible=len(g),used=len(sub),rho=spearmanr(sub.estimate,sub.target).statistic,mae_raw=np.mean(abs(e)),mae_shrunk=np.mean(abs(z)),mae_zero=np.mean(abs(sub.target)),gain=np.mean(r),lo=lo,hi=hi,within2=np.mean(abs(e)<=2*np.hypot(sub.sigma,sub.measured_err))))
    print(table(checks,'recovery').round(4).to_string(index=False))
    # Quantify the effect of amplitude selection separately from a measurement precision cut.
    a=csv('features');a=a[a.arm=='H'].set_index('oid').loc[h.index];b=[]
    for sample,sel in [('sparse',sp),('all',np.ones(len(h),bool))]:
        for name,mask in [('all',np.ones(len(h),bool)),('measured',a.rate_any),('signal',a.rate_strong),('precise',a.rate_ok),('joint',a.j_rate.notna()),('joint_precise',a.j_err<=.015)]:
            q=sel&mask
            b.append(dict(sample=sample,criterion=name,parents=sum(q),Ia=sum(q&(y==0)),II=sum(q&(y==1)),Ibc=sum(q&(y==2)),fraction=sum(q&(y==2))/sum(q),typical_abs_rate=a.loc[q,'dc'].abs().median(),median_error=a.loc[q,'err_dc'].median(),span=a.loc[q,'span'].median()))
    table(b,'availability')
if __name__=='__main__':run()

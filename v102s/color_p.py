"""Exploratory development-only follow-up. Separate lag, shoulder, level and color evolution."""
from metrics_p import *
from evaluate_p import masks
from fit_p import LABELS
from concurrent.futures import ThreadPoolExecutor
TERMS=['lag','shoulder','peak_color','color_evolution']
NAMES=['gr']+['+'.join(k for i,k in enumerate(TERMS) if j&(1<<i)) for j in range(1,16)]
def measured(d,ext):
    # One g-r color per UTC night. Only same-night >=3 sigma detections in both filters. No borrowed color.
    good=d[d[:,2]>=3*d[:,3]]
    stamp=np.floor(good[:,0]);obs=[]
    for night in np.unique(stamp):
        u=good[stamp==night]
        if len(set(u[:,1]))<2:continue
        m=[];v=[];tm=[]
        for i in range(2):
            t,b,f,e=u[u[:,1]==i].T
            w=e**(-2);mean=(w@f)/w.sum()
            m.append(27.5-2.5*np.log10(mean)-ext*[3.30,2.29][i])
            v.append((2.5/np.log(10))**2/w.sum()/mean**2)
            tm.append((w@t)/w.sum())
        if abs(tm[0]-tm[1])<=.5:obs.append([np.mean(tm)-d[0,0],m[0]-m[1],sum(v)])
    x=np.full(8,np.nan)
    if len(obs):
        t,c,v=np.array(obs).T
        x[:4]=c[0],np.median(c),c[-1],np.sqrt(v[0])
        if np.ptp(t)>=5:
            w=1/(v+.05**2);a=t-np.average(t,weights=w);den=w@(a*a)
            x[4:]=c[-1]-c[0],(w*a)@c/den,den**-.5,np.sqrt(v[-1]+v[0])
    return x
def more():
    a=np.load(R/'main.npz');b=np.load(R/'dense_grid.npz')
    assert np.array_equal(a['ids'][:N],b['ids']) and np.array_equal(a['names'],b['names'])
    v=a['fit'][1,:N];u=b['fit']
    # Preserve empirical support masks and combine within- and between-grid variances.
    assert np.array_equal(np.isfinite(u),np.isfinite(v))
    mix=(v+u)*.5
    mix[:,13:26]=np.sqrt(.5*(v[:,13:26]**2+u[:,13:26]**2)+.25*(v[:,:13]-u[:,:13])**2)
    z=np.load(R/'base.npz')
    measured_color=np.vstack([measured(d,e) for d,e in zip(joblib.load(R/'curves.joblib')[:N],z['dust'])])
    def cols(*args):return np.column_stack([a['gr'][:N],*args]).astype('f4')
    parts=[v[:,6],v[:,7],v[:,8],v[:,9:11]]
    x={name:cols(*[r for k,r in enumerate(parts) if j&(1<<k)]) for j,name in enumerate(NAMES)}
    observer=lambda w:np.column_stack([w[:,:11],w[:,13:28]])
    x.update(measured=cols(measured_color),measured_mask=cols(np.isfinite(measured_color)),observer=cols(observer(v)),
        observer_dense=cols(observer(u)),color_dense=cols(u[:,6:11]),observer_mix=cols(observer(mix)),
        observer_measured=cols(observer(v),measured_color),observer_measured_mask=cols(observer(v),np.isfinite(measured_color)),
        dense_measured=cols(observer(u),measured_color))
    np.savez_compressed(R/'color_support.npz',ids=b['ids'],measured=measured_color,mixture=mix)
    return x
def main():
    C.verify(R/'forecast_seal.json');C.verify(R/'design_seal.json')
    h,_=cohort();y=h.truth.map(B.codes).to_numpy(int);q=h.quality.to_numpy()
    x=more()
    p={n:np.full((N,4),np.nan) for n in x}
    def one(k):
        tr,ca,th,ix=roles(h,k);ca=ca[ca<MAIN];th=th[th<MAIN];v=np.r_[ca,th,ix]
        w=1/np.sqrt(np.bincount(y[tr])[y[tr]]);w/=w.mean()
        for name,X in x.items():
            model=T.fitmodel('lgb',X,y,tr,w,105061+k,False)
            raw=T.forecast(model,X[v])
            par=T.calibrate(raw,y[v],q[v],len(ca),len(th),0)
            p[name][ix]=score(raw[-len(ix):],par)
        print('Color fold',k,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(one,range(5)))
    with np.load(R/'development.npz') as b:
        for name,old in [('gr','gr'),(NAMES[-1],'color'),('observer','observer')]:
            assert np.allclose(p[name],b[old],atol=1.e-9,rtol=0)
    np.savez_compressed(R/'color_predictions.npz',ids=h.index.to_numpy(str),**p)
    g=masks(h)
    groups={k:g[k] for k in ['combined','well','sparse','main_sparse','outside_sparse']}
    out=evaluate_frame('color',h,y,p,groups)
    paired=draws(y,p,~q,'sparse',list(p),True,NAMES,TERMS,'color_effects.csv')
    paired+=draws(y,p,~q,'sparse',['observer','observer_dense','observer_mix','observer_measured','observer_measured_mask'],False)
    dump(pd.DataFrame(paired),'color_paired')
    a=np.load(R/'main.npz')['fit'][1,:N];u=np.load(R/'dense_grid.npz')['fit']
    t=np.load(R/'color_support.npz')['measured']
    values=[]
    for group,mask in groups.items():
        for j,name in enumerate(LABELS):
            v=abs(a[mask,j]-u[mask,j])
            values.append(dict(group=group,field=name,n=int(np.isfinite(v).sum()),median=np.nanmedian(v),p90=np.nanquantile(v,.90),
                old_collapsed=sum(a[mask,26]<5),dense_collapsed=sum(u[mask,26]<5),observed_color=np.isfinite(t[mask,0]).sum(),
                observed_change=np.isfinite(t[mask,4]).sum()))
    dump(pd.DataFrame(values),'resolution')
    print(out.query("group=='sparse'").sort_values('AP',ascending=False)[['key','TP','FP','AP','loss']].head(7).round(4).to_string(index=False))
if __name__=='__main__':main()

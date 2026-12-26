"""V10.2S nested comparisons, before joining any retrospective classifications."""
from features_p import *
from balance import rake
from concurrent.futures import ThreadPoolExecutor
F=R/'rotations';M=R/'models'
def init():
    global h,y,q,x,ok,checks,cov
    h,z=cohort()
    h['field']=df(A/'parents.csv').field
    y=h.truth.map(B.codes).to_numpy(int);q=h.quality.to_numpy()
    x,ok=features()
    checks={m:features(m) for m in ['stress','day30']}
    assert ok[:N].all()
    cov=np.column_stack([h.year.values-2018,np.digitize(h.diffmaglim,[19,19.5,20,20.5,21]),np.digitize(h.med_depth,[19.5,20,20.5]),
        np.digitize(h.nights,[4,7,11,16]),np.digitize(h.balance,[.05,.25,.4]),np.digitize(h.span,[8,20,40,65]),h.first_band]).astype(int)
def freeze():
    F.mkdir(exist_ok=True);M.mkdir(exist_ok=True)
    path=R/'design_seal.json'
    if not path.exists():
        for m in ['forecast','design','joint','outside']:C.verify(A/(m+'_seal.json'))
        files=[P/(k+'.py') for k in 'sky_p supplement host_p limits_p common_p data_p fit_p reconstruct_p features_p train_p'.split()]
        files+=[P/'design.json',J/'reproduction.json',D/'reproduction.json',A/'joint_seal.json',*sorted((A/'extension').glob('rot*.npz')),
            *sorted((S/'tap').glob('*')),*sorted((S/'supplement').glob('*.gz')),S/'missing.csv',S/'supplement.done',S/'tap.done',
            *[R/n for n in ['base.npz','main.npz','day30.npz','stress.npz','pretrigger.csv.gz','candidates.csv.gz','hosts.csv',
                'curves.joblib','limits.joblib','censored.csv.gz','unbounded.csv.gz','hidden_nights.csv']]]
        C.lock(path,files)
    print('Locked inputs',C.verify(path),flush=True)
def partition(rep):
    if rep>=30:
        t=rep-25
        tr,ca,th,ix=roles(h if t==5 else h.iloc[:MAIN],t)
    else:
        with np.load(A/'extension'/f'rot{rep:02}.npz') as b:
            tr,ca,th,ix=(b[key] for key in ['tr','ca','th','ix'])
        for v,u in zip([tr,ca,th,ix],roles(h,rep%5)):assert set(v)<=set(u)
    ca=ca[ca<MAIN];th=th[th<MAIN]
    splitcheck([tr,ca,th,ix])
    return tr,ca,th,ix
def fit(name,train,seed):
    use=train[train<MAIN] if name in TRANSFER else train
    truth=y[use];w=1/np.sqrt(np.bincount(truth)[truth])
    if name in ['balanced','gr_balanced']:
        for c in range(3):
            j=~q[use]&(truth==c)
            adj=rake(np.ones(j.sum()),cov[use[j]],cov[use[~q[use]]])
            w[j]*=adj/adj.mean()
    w/=w.mean()
    j=truth!=1
    if name.startswith('pair'):
        # Separate Ia / Ibc classifier. Preserve the initial II mass.
        clf=T.A.model('lgb',seed+1)
        clf.fit(x[name][use[j]],(truth[j]==2).astype(int),sample_weight=w[j]/w[j].mean())
    elif name.endswith('direct'):
        clf=T.A.trainstage('lgb','direct',x[name],y,use,w,seed+1)[0]
    else:clf=None
    return T.fitmodel('lgb',x[name],y,use,w,seed,False)[0],clf
def infer(name,model,data):
    raw=T.forecast((model[0],None),data)
    if model[1] is None:return raw
    p=model[1].predict_proba(data)[:,1]
    if name.startswith('pair'):
        total=raw[:,0]+raw[:,2]
        raw[:,0]=total*(1-p);raw[:,2]=total*p
    else:
        raw[:,:2]*=((1-p)/(1-raw[:,2]).clip(1.e-12))[:,None]
        raw[:,2]=p
    assert np.allclose(raw[:,:3].sum(1),1)
    return raw
def rotation(rep):
    dest=F/f'rot{rep:02}.npz'
    stamp=B.sha(R/'design_seal.json')
    if dest.exists():
        with np.load(dest) as b:assert b['stamp'].item()==stamp
        return
    tr,ca,th,ix=partition(rep);v=np.r_[ca,th,ix]
    regular=rep<5
    seed=105061+rep if regular else 109000+rep
    names=TAGS+EXTRA if regular else (REFIT if rep<30 else CHECK+TRANSFER)
    out={};params=[]
    for key in names:
        cl=fit(key,tr,seed)
        raw=infer(key,cl,x[key][v])
        p=T.calibrate(raw,y[v],q[v],len(ca),len(th),0)
        params.append(p)
        out[key]=score(raw[-len(ix):],p,ok[ix])
        if rep<30 and key in ['gr','gr_balanced','gr_source1']:
            with np.load(A/'extension'/f'rot{rep:02}.npz') as b:
                tag={'gr':'expanded','gr_balanced':'expanded_balance','gr_source1':'uniform'}[key]
                assert np.allclose(out[key],b[tag],rtol=0,atol=1e-9,equal_nan=True),(rep,key)
        if regular:
            out['raw_'+key]=raw[-len(ix):]
            if key in CHECK:
                for mode,(x0,ok0) in checks.items():
                    out[mode+'_'+key]=score(infer(key,cl,x0[key][ix]),p,ok0[ix])
    temp=dest.with_suffix('.part.npz')
    np.savez_compressed(temp,stamp=stamp,tr=tr,ca=ca,th=th,ix=ix,params=params,names=names,**out)
    temp.replace(dest)
    print('Completed',rep,len(names),'policies',len(ix),'held out',flush=True)
def forecasts():
    mark=R/'forecast_seal.json'
    if mark.exists():C.verify(mark);return
    C.verify(R/'design_seal.json')
    full,_,unseen,te=B.dataset()
    ids=np.load(R/'base.npz')['ids'][N:]
    assert np.array_equal(ids,full.index[te]) and (unseen[te]<0).all() and not set(h.parent)&set(full.parent.values[te])
    train=np.arange(N)
    ca=np.flatnonzero((h.fold.values<2)&(train<MAIN));th=np.flatnonzero((h.fold.values>=2)&(train<MAIN))
    v=np.r_[ca,th]
    assert len(set(v))==MAIN
    pred={};pars={}
    for name in TAGS+EXTRA:
        oof=np.full((N,6),np.nan)
        for k in range(5):
            with np.load(F/f'rot{k:02}.npz') as b:oof[b['ix']]=b['raw_'+name]
        assert np.isfinite(oof).all()
        par=T.calibrate(oof[v],y[v],q[v],len(ca),len(th),0)
        pars[name]=par.tolist()
        clf=fit(name,train,105066)
        joblib.dump(clf,M/(name+'.joblib'),compress=1)
        pred[name]=score(infer(name,clf,x[name][N:]),par,ok[N:])
    (M/'calibration.json').write_text(json.dumps(pars,indent=2))
    np.savez_compressed(M/'unlabelled.npz',ids=ids,**pred)
    rotations=[F/f'rot{rep:02}.npz' for rep in range(32)]
    C.lock(mark,[R/'design_seal.json',*rotations,*sorted(M.glob('*'))])
    print('Forecast lock',C.verify(mark),len(ids),flush=True)
if __name__=='__main__':
    freeze();init()
    with ThreadPoolExecutor(2) as pool:list(pool.map(rotation,[*range(5),30,31,*range(5,30)]))
    forecasts()

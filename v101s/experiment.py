"""Prespecified sparse population ablation. The archive label file is not loaded here."""
from balance import *
from concurrent.futures import ThreadPoolExecutor
F=R/'fits';M=R/'models'
def init():
    global h,x,y,q,old,old_x,old_y,old_q,old_ok,ids,target,cov
    h=df(R/'parents.csv')
    assert h.index.is_unique and h.parent.is_unique
    with np.load(R/'gr.npz') as b:
        assert np.array_equal(h.index,b['ids'])
        x=b['gr']
    y=h.truth.map(B.codes).to_numpy(int);q=h.quality.values
    old=base();old_y=old.truth.map(B.codes).to_numpy(int);old_q=old.Q_D.values
    with np.load(D/'results/main.npz') as a:
        ids=a['ids'];old_x=a['gr'];old_ok=a['ok']
    assert np.array_equal(old.index,ids[:len(old)]) and not set(h.index)&set(ids[len(old):])
    target=df(R/'target.csv')
    cov=bins(h)
def bag(k,rep):
    parts=roles(h,k)
    if rep<0:return parts
    rng=np.random.default_rng(101531+rep)
    def resample(u):
        groups=h.iloc[u].groupby(['fold','truth','quality','origin']).indices
        return np.sort(np.concatenate([rng.choice(u[j],len(j)) for j in groups.values()]))
    return list(map(resample,parts))
def prepare(k):
    with np.load(OUT/f'views_{k}.npz') as b:
        tr=roles(h,k)[0]
        assert np.array_equal(b['tr'],tr)
        aug=b['gr'];donor=b['donor']
        assert set(donor[donor>=0])<=set(tr)
    goal=target[splits(target,k)[0]]
    assert set(goal.index)&set(h.index)<=set(h.index[tr])
    return np.vstack([x,aug]),np.tile(y,2),donor,goal,bins(goal)
def fit(u,v,w,tag,seed,donor,arr,yy):
    keep=w>0;train=u[keep];mass=w[keep]
    if tag in TAGS[4:]:
        use=donor[train]>=0
        more=mass[use]*.35
        mass=mass.copy();mass[use]*=.65
        train=np.r_[train,train[use]+len(h)];mass=np.r_[mass,more]
    assert np.allclose(np.bincount(u,weights=w,minlength=len(h)),np.bincount(train%len(h),weights=mass,minlength=len(h)))
    clf=T.fitmodel('lgb',arr,yy,train,mass,seed,False)
    return clf
def score(raw,par,ok=None):
    assert len(par)==4 and par[2]==par[3]
    if ok is None:ok=np.ones(len(raw),bool)
    out=np.full((len(raw),4),np.nan);out[:,3]=-1
    p,d=T.score(raw[ok],np.zeros(sum(ok),bool),0,par)
    out[ok]=np.column_stack([p,d])
    return out
def cal(raw,ca,th):
    j=np.r_[ca,th]
    return T.calibrate(raw,y[j],q[j],len(ca),len(th),0)
def oldmodel(k):
    tr,ca,th,ix=T.roles(old,k)
    u,w,_,_=T.sampling(old,tr[old_ok[tr]],'preserve')
    c=ca[old_ok[ca]];b=th[old_ok[th]];v=np.r_[c,b,ix]
    clf=T.fitmodel('lgb',old_x,old_y,u,w,105061+k,False)
    r=T.forecast(clf,old_x[v])
    par=T.calibrate(r,old_y[v],old_q[v],len(c),len(b),0)
    with np.load(D/f'results/fits/outer_{k}.npz') as a:
        assert np.array_equal(a['ids'],ix)
        assert np.allclose(score(r[-len(ix):],par,old_ok[ix]),a['gr'],equal_nan=True,atol=1.e-9)
    return clf,par,ix
def job(args):
    k,rep=args;dest=F/(f'outer{k}.npz' if rep<0 else f'boot{rep:02}.npz')
    stamp=B.sha(R/'design_seal.json')
    if dest.exists():
        with np.load(dest) as b:assert b['stamp'].item()==stamp
        return
    tr,ca,th,ix=bag(k,rep)
    splitcheck([tr,ca,th,ix])
    v=np.r_[ca,th,ix]
    arr,yy,donor,goal,g=prepare(k)
    tags=TAGS+EXTRA if rep<0 else ['uniform','full','shared_only']
    seed=105061+k if rep<0 else 105641+rep
    pred={};pars=[];meta={};support=[];detail=[];pairs=[];weights_log=[]
    if rep<0 and k<5:
        cl,original,idx=oldmodel(k)
        splitcheck([old.index[T.roles(old,k)[0]],h.index[ix]])
        r=T.forecast(cl,x[v])
        calibrated=cal(r,ca,th)
        for name,par in [('legacy',original),('legacy_recal',calibrated)]:
            pred[name]=score(r[-len(ix):],par);pars.append(par)
        meta['legacy_ids']=idx
        meta['bridge_legacy']=score(T.forecast(cl,old_x[idx]),original,old_ok[idx])
    for tag in tags:
        w,adj,logs=weights(h,y,q,tr,tag,cov,g)
        model=fit(tr,v,w,tag,seed,donor,arr,yy)
        raw=T.forecast(model,x[v])
        par=cal(raw,ca,th)
        pred[tag]=score(raw[-len(ix):],par)
        pars.append(par)
        if rep<0:
            meta['raw_'+tag]=raw[-len(ix):];meta['weight_'+tag]=w
            if k<5:meta['bridge_'+tag]=score(T.forecast(model,old_x[idx]),par,old_ok[idx])
            s,d=diagnostics(h,y,q,tr,w,goal,tag,k)
            support.extend(s);detail.extend(d)
            if len(logs):pairs.extend([dict(rotation=k,**r) for r in logs])
    if rep<0:
        for name,rows in [('balance',support),('smd',detail),('matches',pairs)]:pd.DataFrame(rows).to_csv(F/f'{name}{k}.csv',index=False)
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,stamp=stamp,train=tr,cal=ca,th=th,ix=ix,names=np.array(list(pred)),params=np.array(pars),**pred,**meta)
    tmp.replace(dest)
    print(dest.stem,len(pred),'policies',len(ix),'assessed',flush=True)
def freeze():
    F.mkdir(exist_ok=True);M.mkdir(exist_ok=True)
    mark=R/'design_seal.json'
    if not mark.exists():
        verify_prev()
        files=[P/(k+'.py') for k in 'acquire shared frame linkage dust form views balance experiment'.split()]+[P/'design.json',*S.glob('*'),
           *R.glob('*.csv*'),R/'frame.sha256',R/'stream.joblib',R/'gr.npz',*OUT.glob('*.npz'),PR/'reproduction.json',D/'reproduction.json',
           ROOT/'v101/sources/bts_screen.csv',B.V/'inputs/identity_records.csv.gz',B.V/'inputs/dataset_spec_pruned.csv',B.V/'features/nuclear.csv',
           B.V/'results/IIb_screen.csv',B.V/'results/yse_screen.csv',B.S/'v97.csv']
        assert all(p.is_file() for p in files)
        C.lock(mark,files)
    print('Design files',C.verify(mark),flush=True)
def forecast():
    path=R/'forecast_seal.json'
    if path.exists():C.verify(path);return
    C.verify(R/'design_seal.json')
    full,_,unknown,te=B.dataset()
    pos=np.arange(len(old),len(ids))
    assert np.array_equal(ids[pos],full.index[te]) and (unknown[te]<0).all() and not set(full.parent.values[te])&set(h.parent)
    tags=TAGS+EXTRA
    raw={k:np.full((len(h),6),np.nan) for k in tags}
    for k in range(5):
        with np.load(F/f'outer{k}.npz') as b:
            for tag in tags:raw[tag][b['ix']]=b['raw_'+tag]
    ca=np.flatnonzero(h.fold.values<2);th=np.flatnonzero(h.fold.values>=2);tr=np.arange(len(h))
    arr,yy,donor,goal,g=prepare(7)
    out={};params={}
    for tag in tags:
        assert np.isfinite(raw[tag]).all()
        par=cal(raw[tag][np.r_[ca,th]],ca,th)
        params[tag]=par.tolist()
        w,_,_=weights(h,y,q,tr,tag,cov,g)
        cl=fit(tr,pos,w,tag,105066,donor,arr,yy)
        joblib.dump(cl,M/(tag+'.joblib'),compress=1)
        out[tag]=score(T.forecast(cl,old_x[pos]),par,old_ok[pos])
    (M/'calibration.json').write_text(json.dumps(params,indent=2))
    np.savez_compressed(M/'unlabelled.npz',ids=ids[pos],**out)
    C.lock(path,[R/'design_seal.json',*M.glob('*'),*F.glob('*')])
    print('Sealed',C.verify(path),'files and',len(out)*len(pos),'individual forecasts')
def main():
    freeze();init()
    with ThreadPoolExecutor(2) as pool:list(pool.map(job,[(k,-1) for k in range(7)]+[(i%5,i) for i in range(25)]))
    forecast()
if __name__=='__main__':main()

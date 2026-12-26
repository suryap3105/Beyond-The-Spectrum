"""Paired, pre-specified historical re-training. Later truths are inaccessible to this program."""
from blocks import *
from concurrent.futures import ProcessPoolExecutor
D=json.loads((P/'design.json').read_text())
O=R/'fits';M=R/'models'
BITS=D['factors']
def label(i):return '_'.join(k for j,k in enumerate(BITS) if i>>j&1) or 'gr'
FULL=label(15)
TAGS=[label(i) for i in range(16)]+D['controls'][1:]
def build():
    global h,y,q,data,waves,joined,ordinary
    h=T.read().query('clean').copy()
    y=h.truth.map(B.codes).to_numpy(int); q=h.Q_D.to_numpy(bool)
    data=inputs()
    waves={tag:inputs(tag) for tag in ['day30','joint']}
    assert np.array_equal(data['ids'][:len(h)],h.index)
    assert h.parent.is_unique and len(h)==5057
    assert np.all(h.clean) and np.all(np.isin(y,[0,1,2]))
    with np.load(R/'merged.npz') as a:
        assert np.array_equal(a['ids'],data['ids'])
        joined={k:a[k] for k in a.files}
    joined['host']=luminosity(*data['host'][:,:2].T.astype(float),joined['peak'])
    ordinary=np.arange(len(h))
def matrix(tag,x):
    if tag.startswith('merged'):
        return (joined['gr'] if tag=='merged' else np.column_stack([joined['gr'],joined['host']])),joined['ok']
    if tag.endswith('_gr'):tag='gr'
    if tag.endswith('_all'):tag=FULL
    cols=[x['gr']]
    if tag!='gr':
        if tag in x:cols.append(x[tag])
        else:cols.extend(x[field] for field in tag.split('_'))
    return np.column_stack(cols),x['ok']
def population(tag):
    return 'survey' if tag.startswith('survey_') else 'dated' if tag.startswith('dated_') else 'preserve'
def score(raw,ok,param):
    assert len(param)==4 and param[2]==param[3]
    z=np.full((len(raw),4),np.nan);z[:,3]=-1
    if ok.any():
        p,d=T.score(raw[ok],np.zeros(sum(ok),bool),0,param)
        assert np.allclose(p.sum(1),1.) and np.all(d>=0)
        z[ok]=np.column_stack([p,d])
    return z
def stress(test,models,ix):
    ans={}
    for f in ['minus','plus','wrong','rival','strict','joint','day30']:
        v=waves.get(f,data)
        model,params=models[FULL]
        a,ok=matrix(FULL,v if f in waves else dict(v,host=v[f]))
        ans['test_'+f]=score(T.forecast(model,a[ix]),ok[ix],params)
        if f in waves:
            model,params=models['gr']
            ans['test_gr_'+f]=score(T.forecast(model,v['gr'][ix]),ok[ix],params)
    return ans
def route(outs,x,ids):
    masks=sum((1<<j)*np.isfinite(x[k][ids]).any(axis=1).astype(int) for j,k in enumerate(BITS))
    out=outs['gr'].copy()
    for i in range(1,16):
        j=masks==i
        out[j]=outs[label(i)][j]
    assert np.allclose(out[masks==0],outs['gr'][masks==0],equal_nan=True)
    outs['routed']=out
    for key in ['host','spec','photo']:
        outs['fallback_'+key]=np.where(np.isfinite(x[key][ids,:1]),outs[key],outs['gr'])
def run_one(task):
    k,rep=task
    dest=O/(f'outer_{k}.npz' if rep<0 else f'refit_{rep:02}.npz')
    mark=B.sha(R/'plan.json')
    if dest.exists():
        with np.load(dest) as a:assert a['stamp'].item()==mark
        return
    tr,ca,th,ix=T.roles(h,k,rep)
    tags=TAGS if rep<0 else ['gr','host',FULL]
    out={};extra={};models={};pars=[];cache={}
    for tag in tags:
        pop=population(tag)
        a,ok=matrix(tag,data)
        key=pop,tag.startswith('merged')
        if key not in cache:
            t,w,_,_=T.sampling(h,tr[ok[tr]],pop)
            assert set(t)<=set(tr) and ok[t].all()
            cache[key]=t,w
            extra[pop+str(key[1])+'_train']=t
            extra[pop+str(key[1])+'_weight']=w
        t,w=cache[key]
        c=ca[ok[ca]];u=th[ok[th]]
        v=np.r_[c,u,ix]
        seed=105061+k if rep<0 else 105541+rep
        model=T.fitmodel('lgb',a,y,t,w,seed,False)
        raw=T.forecast(model,a[v])
        par=T.calibrate(raw,y[v],q[v],len(c),len(u),0)
        out[tag]=score(raw[-len(ix):],ok[ix],par)
        if rep<0:extra[tag+'_raw']=raw[-len(ix):]
        pars.append(par)
        if tag in ['gr',FULL]:models[tag]=(model,par)
    if rep<0:
        out.update(stress(out,models,ix))
        route(out,data,ix)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,stamp=mark,ids=ix,train=tr,cal=ca,cut=th,names=np.array(tags),policies=np.array(list(out)),
                        params=np.array(pars),**out,**extra)
    tmp.replace(dest)
    print(dest.stem,len(tags),'fits',len(ix),'test parents',flush=True)
def freeze():
    O.mkdir(exist_ok=True);M.mkdir(exist_ok=True)
    plan=R/'plan.json'
    if not plan.exists():
        paths=[P/(s+'.py') for s in 'survey alerts infrared hosts cadence blocks recover study'.split()]
        paths+=[P/'design.json',PRE/'reproduction.json',PRE/'results/roster.csv',PRE/'results/curves.joblib',
            ROOT/'v101/results/parents.csv',B.V/'inputs/visits.joblib',*S.rglob('*')]
        paths+=[R/n for n in ['hosts.csv','candidates.csv.gz','acquisition.csv','observations.joblib','supplement.csv.gz','main.npz','day30.npz','joint.npz','merged.npz']]
        assert all(i.exists() for i in paths)
        C.lock(plan,paths)
    print('Locked',C.verify(plan),'inputs',flush=True)
def forecast_archive():
    C.verify(R/'plan.json')
    if (R/'forecast_seal.json').exists():C.verify(R/'forecast_seal.json');return
    build()
    full,_,t,te=B.dataset()
    ids=np.arange(len(h),len(data['ids']))
    assert np.array_equal(full.index[te],data['ids'][ids]) and np.all(t[te]<0) and not set(full.parent.values[te])&set(h.parent)
    bank={tag:np.full((len(h),6),np.nan) for tag in TAGS}
    for k in range(5):
        with np.load(O/f'outer_{k}.npz') as a:
            ix=a['ids']
            assert np.array_equal(ix,T.roles(h,k)[3]) and a['stamp'].item()==B.sha(R/'plan.json')
            for tag in TAGS:bank[tag][ix]=a[tag+'_raw']
    cal=h.dated.values&(h.fold.values<2);th=h.dated.values&~cal
    pred={};pars={};models={}
    for tag in TAGS:
        a,ok=matrix(tag,data)
        t,w,_,_=T.sampling(h,ordinary[ok[ordinary]],population(tag))
        c=np.flatnonzero(cal&ok[ordinary]);u=np.flatnonzero(th&ok[ordinary]);v=np.r_[c,u]
        assert np.isfinite(bank[tag][v]).all()
        par=T.calibrate(bank[tag][v],y[v],q[v],len(c),len(u),0)
        model=T.fitmodel('lgb',a,y,t,w,105066,False)
        pred[tag]=score(T.forecast(model,a[ids]),ok[ids],par)
        if tag in ['gr',FULL]:models[tag]=(model,par)
        joblib.dump(model,M/(tag+'.joblib'),compress=1)
        pars[tag]=dict(parameters=par.tolist(),train=len(t),cal=len(c),threshold=len(u))
    route(pred,data,ids)
    pred.update(stress(pred,models,ids))
    (M/'parameters.json').write_text(json.dumps(pars,indent=2,allow_nan=False))
    np.savez_compressed(M/'unlabelled.npz',ids=data['ids'][ids],**pred)
    C.lock(R/'forecast_seal.json',[R/'plan.json',*M.glob('*'),*O.glob('outer_*.npz')])
    print('Sealed',len(pred),'forecasts per archive parent on',len(ids),'parents',C.verify(R/'forecast_seal.json'),'files')
if __name__=='__main__':
    freeze()
    with ProcessPoolExecutor(2,initializer=build) as pool:
        list(pool.map(run_one,[(k,-1) for k in range(5)]+[(j%5,j) for j in range(25)]))
    forecast_archive()

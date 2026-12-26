"""Frozen historical rotations, no exposure to held external labels during fitting."""
from core_c import *
from train_p import infer
from shared import ranks
F=R/'rotations';M=R/'models'
FACTORS=['measured','local_color','uncertainty','conditional']
TAGS=['observer','direct_color','local','color_both','uncertainty','direct_unc','local_unc','corrected',
      'pair_observer','pair_direct_color','pair_local','pair_both','pair_unc','pair_direct_unc','pair_local_unc','pair_corrected']
EXTRA=['gr','no_limits','mask','peak','corrected_mask','gr_direct_color','gr_peak']
CHECK=['gr','observer','corrected','pair_corrected','direct_color','local','mask','no_limits']
REPEAT=['gr','observer','corrected','pair_corrected','direct_color']
def matrix():
    a=dict(np.load(R/'features.npz'))
    m=a['measured'];d=a['diagnostic'];p=a['anchored'];f=a['observer'];g=a['gr']
    blocks=[m,p,d]
    stack=lambda *xs:np.column_stack(xs).astype('f4')
    x={k:stack(f,*[v for j,v in enumerate(blocks) if i&(1<<j)]) for i,k in enumerate(TAGS)}
    x.update(gr=g.astype('f4'),no_limits=a['no_limits'].astype('f4'),mask=stack(f,np.isfinite(np.column_stack(blocks)),d[:,-2:]),
             peak=stack(f,p[:,0]),corrected_mask=stack(f,m,np.isfinite(p),np.isfinite(d)),gr_direct_color=stack(g,m),gr_peak=stack(g,p[:,0]))
    assert all(not np.isinf(v).any() for v in x.values())
    return x,a['ids']
def init():
    global h,q,y,x,ids
    h=records();h['field']=df(A/'parents.csv').field
    q=h.quality.values;y=h.truth.map(B.codes).to_numpy(int)
    x,ids=matrix()
    assert np.array_equal(h.index,ids[:N]) and np.array_equal(ids[N:],df(R/'external_screen.csv').query("reason=='eligible'").index)
def freeze():
    verify()
    F.mkdir(exist_ok=True);M.mkdir(exist_ok=True)
    path=R/'design_seal.json'
    if not path.exists():
        items=[P/(file+'.py') for file in ['core_c','fresh_c','prepare_c','train_c','measure_c','budget_c','metrics_c']]
        items+=[P/'design.json',X/'reproduction.json',J/'reproduction.json',J/'sources/additional/bts_all.csv',
                *sorted(S.glob('*detection_*')),*[R/k for k in ['features.npz','hidden_colors.csv','external_screen.csv','external.joblib','external_positions.csv','external_labels.csv']]]
        C.lock(path,items)
    print('Design',C.verify(path),flush=True)
def part(rep):
    with np.load(U/'rotations'/f'rot{rep:02}.npz') as b:
        tr,ca,th,ix=(b[k] for k in ['tr','ca','th','ix'])
    splitcheck([tr,ca,th,ix])
    assert max(ca)<MAIN and max(th)<MAIN
    return tr,ca,th,ix
def fit_one(key,tr,seed):
    w=1/np.sqrt(np.bincount(y[tr])[y[tr]]);w/=w.mean()
    flat=T.fitmodel('lgb',x[key],y,tr,w,seed,False)[0]
    other=None
    if key.startswith('pair'):
        j=y[tr]!=1
        other=T.A.model('lgb',seed+1)
        other.fit(x[key][tr[j]],(y[tr[j]]==2).astype(int),sample_weight=w[j]/w[j].mean())
    return flat,other
def rotation(rep):
    dest=F/f'rot{rep:02}.npz';stamp=B.sha(R/'design_seal.json')
    if dest.exists():
        with np.load(dest) as b:assert b['stamp'].item()==stamp
        return
    tr,ca,th,ix=part(rep);v=np.r_[ca,th,ix]
    names=TAGS+EXTRA if rep<5 else (REPEAT if rep<30 else CHECK)
    out={};pars=[]
    for key in names:
        model=fit_one(key,tr,105061+rep if rep<5 else 109000+rep)
        raw=infer(key,model,x[key][v])
        par=T.calibrate(raw,y[v],q[v],len(ca),len(th),0);pars.append(par)
        out[key]=score(raw[-len(ix):],par)
        if rep<5:
            out['raw_'+key]=raw[-len(ix):]
            if key in ['gr','observer']:joblib.dump(model,F/(str(rep)+'_'+key+'.joblib'),compress=1)
        if key in ['gr','observer','no_limits','pair_observer']:
            with np.load(U/'rotations'/f'rot{rep:02}.npz') as b:
                if key in b:assert np.allclose(out[key],b[key],rtol=0,atol=1.e-9),(rep,key)
    np.savez_compressed(dest,stamp=stamp,names=names,params=pars,ix=ix,**out)
    print(rep,'held out',len(ix),flush=True)
def forecast():
    path=R/'forecast_seal.json'
    if path.exists():C.verify(path);return
    C.verify(R/'design_seal.json')
    idx=np.arange(N);ca=np.flatnonzero((h.fold.values<2)&(idx<MAIN));th=np.flatnonzero((h.fold.values>=2)&(idx<MAIN))
    v=np.r_[ca,th];pred={};pars={}
    for key in CHECK+['pair_observer','gr_direct_color']:
        a=np.full((N,6),np.nan)
        for rep in range(5):
            with np.load(F/f'rot{rep:02}.npz') as b:a[b['ix']]=b['raw_'+key]
        assert np.isfinite(a).all()
        par=T.calibrate(a[v],y[v],q[v],len(ca),len(th),0)
        model=fit_one(key,idx,105066)
        pred[key]=score(infer(key,model,x[key][N:]),par)
        if key in ['observer','gr','no_limits','pair_observer']:
            prior=joblib.load(U/'models'/(key+'.joblib'))
            p0=json.loads((U/'models/calibration.json').read_text())[key]
            assert np.allclose(pred[key],score(infer(key,prior,x[key][N:]),np.array(p0)),rtol=0,atol=1.e-9)
        pars[key]=par.tolist()
        joblib.dump(model,M/(key+'.joblib'),compress=1)
    (M/'parameters.json').write_text(json.dumps(pars,indent=2))
    np.savez_compressed(M/'predictions.npz',ids=ids[N:],**pred)
    C.lock(path,[R/'design_seal.json',*sorted(F.glob('*')),*sorted(M.glob('*'))])
    print('Sealed',C.verify(path))
if __name__=='__main__':
    freeze();init()
    with ThreadPoolExecutor(2) as pool:list(pool.map(rotation,[*range(5),30,31,*range(5,30)]))
    forecast()

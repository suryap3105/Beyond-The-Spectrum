"""Match historical scores, fit operating rules on inner parents, freeze before assessing any new predictions."""
from classify_h import *
VARY=['conditional','bridge']
def measurements():
    global mc,shifted
    mc={};shifted={}
    for mode in MC+STRESS:
        b=read(A/(mode+'_input.npz') if mode in STRESS[:2] else L/(mode+'.npz'))
        if mode in MC+SHIFT:assert np.array_equal(b['ids'],K.ids[:N])
        if mode in MC:mc[mode]=b
        else:shifted[mode]=b
def raw3(p):
    return np.column_stack([p,np.zeros_like(p)])
def calibrate(p,role,mode):
    raw=raw3(p);j=role['cal'];c=K.cell[:N];b=K.binary[:N]
    cf=Z.calibrator(raw[:len(j)],K.y[j],c[j],b[j],mode)
    return cf
def apply(p,cf,mode,c,w):
    return Z.transform(raw3(p),c,w,mode,cf)
def decide(p,cut):
    return np.column_stack([p,np.where(p[:,2]>=cut,2,(p[:,1]>p[:,0]).astype(int))])
def mats(p):
    return K.features['pair_corrected'][p],K.features['gr_peak'][p]
def sample(m,p):
    return m['pair_corrected'][p],m['gr_peak'][p]
def members(models,pos):
    # Axis order is original and bootstrap models, original and modified inputs, parent, class.
    x,z=mats(pos);n=len(pos)
    good=np.stack([mc[m]['ok'][pos] for m in MC])
    xs=[x];zs=[z]
    for i,m in enumerate(MC):
        a,b=sample(mc[m],pos)
        xs.append(np.where(good[i,:,None],a,x))
        zs.append(np.where(good[i,:,None],b,z))
    data=np.vstack(xs);peak=np.vstack(zs)
    raw=heads(models[0],x,z)
    banks={h:[] for h in VARY}
    for m in models:
        v=heads(m,data,peak,False)
        for h in VARY:banks[h].append(v[h].reshape(1+NDRAW,n,3))
    for h in VARY:
        cube=np.stack(banks[h]);banks[h]=cube
        np.testing.assert_allclose(raw[h],cube[0,0],atol=1e-12,rtol=0)
        raw[h+'_boot']=cube[1:,0].mean(0)
        raw[h+'_flux']=cube[0,1:].mean(0)
        raw[h+'_cross']=cube[1:,1:].mean((0,1))
    return raw,banks,good
def variation(cube,coef,cut):
    # Evaluate uncertainty on the same fixed temperature scale. Include the interaction in the total variance.
    p=T.predict(raw3(cube.reshape(-1,3)),0,2,coef[0,:,0].copy()).reshape(cube.shape)
    r=p[1:,1:,:,2];avg=r.mean((0,1))
    across=r.mean(1);within=r.mean(0)
    model=across.var(0);flux=within.var(0)
    residual=r-across[:,None,:]-within[None,:,:]+avg
    interaction=(residual**2).mean((0,1))
    np.testing.assert_allclose(model+flux+interaction,r.var((0,1)),atol=1e-12)
    vote=(r>=cut).mean((0,1));lo,hi=np.quantile(r,[.1,.9],axis=(0,1))
    return np.column_stack([np.sqrt(model),np.sqrt(flux),np.sqrt(interaction),np.sqrt(model+flux+interaction),
            lo,hi,vote,p[1:,0,:,2].std(0),p[0,1:,:,2].std(0)])
def predict_fold(k):
    dst=F/f'fold{k:02}.npz'
    stamp=B.sha(R/'policy_seal.json')
    if dst.exists():
        with np.load(dst) as b:assert b['stamp'].item()==stamp
        return
    s=K.roles(k);ca=s['cal'];th=s['cut'];ix=s['test'];mid=len(ca)+len(th)
    order=np.r_[ca,th,ix];pos,rev=np.unique(order,return_inverse=True);rev=rev.reshape(-1)
    bundle=joblib.load(M/f'fit{k:02}.joblib')
    assert np.array_equal(s['train'],bundle['groups'][0]) and bundle['seed']==K.seed(k)
    models=bundle['models']
    raw,banks,good=members(models,pos)
    a=read(A/'scores'/f'pool{k:02}.npz')
    loc=np.searchsorted(a['pos'],pos)
    assert np.array_equal(a['pos'][loc],pos)
    for name,v in CONTROLS.items():
        if name in raw:
            if v in a:np.testing.assert_allclose(raw[name],a[v][loc,:3],atol=1e-12,rtol=0)
        else:raw[name]=a[v][loc,:3]
    cf={};cuts={};pred={};diagnostics={};entries=[]
    with np.load(A/'predictions'/f'fixed{k:02}.npz') as old:
        assert np.array_equal(ix,old['ix'])
        inherited={key:v[:len(ix)] for key,v in zip(old['keys'],old['outputs'])}
    for name,values in raw.items():
        modes=['legacy','partial'] if name in ['conditional','bridge','bridge_cross','cc_first','ii_first','direct','pairwise'] else ['legacy']
        for mode in modes:
            key=name if mode=='legacy' else name+'_partial'
            par=calibrate(values[rev],s,mode)
            pv=apply(values,par,mode,K.cell[pos],K.binary[pos])[rev]
            assert np.allclose(pv.sum(1),1.) and np.isfinite(pv).all()
            rule=Z.operating(K.y[th],pv[len(ca):mid,2])
            t=rule['cut']
            assert Z.feasible(K.y[th],pv[len(ca):mid,2]>=t)
            cf[key]=par;cuts[key]=t
            pred[key]=decide(pv[mid:],t)
            if name in CONTROLS and Z.tag(CONTROLS[name],'pool',mode) in inherited:
                np.testing.assert_allclose(pred[key],inherited[Z.tag(CONTROLS[name],'pool',mode)],rtol=0,atol=1e-9)
            entries.append(dict(rep=k,key=key,**rule))
    extra={}
    if k<5:
        for name in VARY:
            key=name+'_cross'
            diagnostics[name]=variation(banks[name],cf[key],cuts[key])
            extra['bank_'+name]=banks[name]
        extra.update(mc_ok=good,pos=pos,cal_pos=np.searchsorted(pos,ca),ix_pos=np.searchsorted(pos,ix))
        # Fit reference models only from sealed earlier study files for the two additional feature controls.
        oldmodels={n:joblib.load(A/'models'/f'pool_{CONTROLS[n]}_{k}.joblib') for n in ['peak','observer']}
        def scenario(name):
            ctrl=name=='outside'
            j=np.arange(N,len(K.ids)) if ctrl else ix
            valid=np.ones(len(j),bool) if ctrl else shifted[name]['ok'][j]
            u=j[valid]
            x,z=mats(u) if ctrl else sample(shifted[name],u)
            w=K.binary[u] if ctrl else shifted[name]['well'][u]
            c=K.cell[u] if ctrl else shifted[name]['group'][u]
            if not len(u):raise ValueError('empty scenario')
            other=heads(models[0],x,z)
            for nm,model in oldmodels.items():
                val=z if nm=='peak' else x[:,:K.features['observer'].shape[1]]
                other[nm]=K.infer(CONTROLS[nm],model,val)[:,:3]
            changes=[heads(m,x,z,False) for m in models[1:]]
            for h in VARY:
                # Model mean under a single changed input. The crossed variant is evaluated separately on nominal data.
                other[h+'_boot']=np.mean([v[h] for v in changes],axis=0)
            arr=[]
            for key,p in other.items():
                tmp=np.full((len(j),4),np.nan);tmp[:,3]=-1
                tmp[valid]=decide(apply(p,cf[key],'legacy',c,w),cuts[key])
                arr.append(tmp)
            return np.array(list(other)),np.stack(arr)
        for mode in ['outside',*STRESS]:
            nk,arr=scenario(mode)
            if 'scenario_keys' in extra:assert np.array_equal(nk,extra['scenario_keys'])
            extra['scenario_keys']=nk;extra[mode]=arr
        for h,v in diagnostics.items():extra[h+'_unc']=v
    frame=pd.DataFrame(entries)
    frame.to_csv(F/f'fold{k:02}.csv',index=False)
    write(dst,ix=ix,ca=ca,th=th,keys=list(pred),values=np.stack(list(pred.values())),terms=np.stack(list(cf.values())),
          cutoffs=list(cuts.values()),stamp=stamp,**extra)
    if k<5 or k%5==4:print('Forecast',k,len(pred),len(ix),flush=True)
def run():
    for m in ('measurement','models'):check(m)
    lock('policy',[R/'measurement_seal.json',R/'models_seal.json',P/'predict_h.py'])
    init();measurements()
    with ThreadPoolExecutor(3) as pool:list(pool.map(predict_fold,[*range(5),30,31,*range(32,42),*range(5,30)]))
    lock('forecast',[R/'policy_seal.json',*sorted(F.glob('fold*'))])
if __name__=='__main__':run()

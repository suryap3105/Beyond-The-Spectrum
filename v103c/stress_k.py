"""Recompute coverage without future measurements. Never reuse day-90 group membership for routing."""
from calibrate_k import *
from measure_c import pack
def rebuild(mode):
    h,ext,obs,dust=data()
    x=dict(np.load(U/(mode+'.npz')))
    trigger=np.load(U/'base.npz')['trig']
    assert np.array_equal(x['ids'][:N],h.index)
    flags=x['ok'][:N];g=np.full(N,-1,int);well=np.zeros(N,bool)
    matrices={k:np.full_like(K.features[k][:N],np.nan) for k in MAIN_V}
    for i,((d,l),t,e) in enumerate(zip(obs[:N],trigger,dust)):
        if mode=='day30':
            d=d[d[:,0]<=t+30]
            assert d[:,0].max()<=t+30
        else:
            assert mode=='stress'
            rng=np.random.default_rng(102559+i)
            stamps=np.floor(d[:,0]);dates=np.unique(stamps)
            keep=np.r_[dates[0],dates[1:][rng.random(len(dates)-1)>=.3]]
            d=d[np.isin(stamps,keep)]
            common=rng.normal(size=2)*.5
            noise=rng.normal(size=len(d))+common[d[:,1].astype(int)]
            d[1:,2]+=noise[1:]*d[1:,3]
            l=l[rng.uniform(size=len(l))>=.3]
        assert B.usable(d)==flags[i]
        if not flags[i]:continue
        if i%97==0:assert np.allclose(B.summarize(d,e),x['gr'][i],equal_nan=True,atol=1.e-6)
        b=pack(d,l,e,x['fit'][:,i],x['gr'][i])
        well[i]=V.qd(d)
        g[i]=0 if not np.isfinite(b['measured'][0]) else 3 if well[i] else 2 if np.isfinite(b['measured'][4]) else 1
        matrices['gr_peak'][i]=np.r_[b['gr'],b['anchored'][0]]
        matrices['observer'][i]=b['observer']
        matrices['pair_corrected'][i]=np.r_[b['observer'],b['measured'],b['anchored'],b['diagnostic']]
    np.savez_compressed(R/f'{mode}_input.npz',ok=flags,well=well,group=g,**matrices)
    print(mode,'supported',flags.sum(),'changed coverage',sum(flags&(g!=K.cell[:N])),flush=True)
def assess(mode):
    x=dict(np.load(R/f'{mode}_input.npz'))
    good=x['ok'];gg=x['group'];ww=x['well']
    pred={}
    for k in range(5):
        models={}
        for stem in ['fixed','special']:
            with np.load(F/f'{stem}{k:02}.npz') as b:
                ix=b['ix'];j=ix[good[ix]]
                for key,cf,cut in zip(b['keys'],b['coefficients'],b['cuts']):
                    name,kind,cal,option=key.split('__')
                    if name not in MAIN_V or key not in [tag(name),tag(name,'pool','partial'),tag(name,'pool','partial',1,1),tag(name,'blend','partial',1,1),tag(name,'expert','legacy')]:continue
                    if name not in models:
                        def get(prefix):return joblib.load(M/f'{prefix}_{name}_{k}.joblib')
                        p=infer(name,get('pool'),x[name][j]);z=np.empty_like(p)
                        for flag in (0,1):
                            r=ww[j]==flag
                            if r.any():z[r]=infer(name,get('split'+str(flag)),x[name][j[r]])
                        models[name]=p,z
                    r=route(*models[name],kind);v=transform(r,gg[j],ww[j],cal,cf)
                    out=pred.setdefault(key,np.full((N,4),np.nan));out[ix,3]=-1
                    out[j]=act(v,gg[j],cut)
    groups=K.group_masks()
    groups.update(available_sparse=good&~ww,available_well=good&ww,changed=good&(gg!=K.cell[:N]))
    rows=[]
    for key,v in pred.items():
        assert np.array_equal(v[:,3]>=0,good) and np.isnan(v[~good,:3]).all()
        for group,sel in groups.items():
            if not sum(K.y[sel]==2):continue
            rows.append(dict(scenario=mode,key=key,group=group,**metric(K.y[sel],v[sel])))
    np.savez_compressed(R/(mode+'_calls.npz'),**pred)
    return rows
if __name__=='__main__':
    K.init();C.verify(R/'design_seal.json')
    modes=['day30','stress']
    if 'apply' not in sys.argv:
        for mode in modes:rebuild(mode)
    if 'prepare' not in sys.argv:
        for kind in ['fixed','special']:C.verify(R/(kind+'_seal.json'))
        dump(pd.DataFrame([r for mode in modes for r in assess(mode)]),'stress')

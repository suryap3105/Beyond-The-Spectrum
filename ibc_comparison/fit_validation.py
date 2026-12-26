"""Parameter recovery and sensitivity, independently seeded by event, conditional on fixed visit times."""
from physics import *
from precision_data import DEST,meta,pd,Parallel,delayed,threadpool_limits,CACHE

DRAWS=32
COUNTS=(10,32)

def physical(k,x,amp,z):
    a={n:(v if j==0 or k==0 else np.exp(v)) for j,(n,v) in enumerate(zip(NAMES[k],x))}
    if k==0:
        a['x0']=amp
    if k in [1,3]:
        a['mni']=a['mass']*a['fni']
        a['td']=np.sqrt(.2*a['mass']*MS/(13.7*C*a['v']*1e5))/DAY
    if k==2:
        a['tp']=99*np.sqrt(a['mass']/10)*(a['radius']/500)**(1/6)*a['energy']**(-1/6)
        a['lp']=1.26e42*a['energy']**(5/6)*(a['radius']/500)**(2/3)*(a['mass']/10)**(-.5)
    a['z']=z if z>0 else np.exp(x[-1])
    return a


def simulate(kind,n,rng):
    # Random independent generative draws within a subset of the allowed bounds.
    z=rng.uniform(.012,.12)
    t=np.r_[0.,np.sort(rng.uniform(0,8,n//4)),np.sort(rng.uniform(8,90,n-1-n//4))]
    b=rng.integers(0,2,n)
    b[:2]=[0,1]
    a=np.column_stack([t,b,np.ones(n),np.ones(n)])
    if kind==0:
        x=np.array([rng.uniform(5,15),rng.uniform(-2.4,2.4),rng.uniform(-.14,.36)])
        amp=10**rng.uniform(-3.8,-2.)
        f=np.array([salt_flux(tables()[0],int(j),z,(u-x[0])/(1+z),x[1],x[2])*amp for u,j in zip(t,b)])
    else:
        bounds=[(1.,6.),(5500.,23000.),(.018,.22)]
        if kind==2:
            bounds=[(4.,18.),(.3,3.),(160.,1100.),(.007,.16),(.08,1.9)]
        if kind==3:
            bounds+=[(.7,18.),(1.2,8.)]
        epoch=-rng.uniform(.25,2.) if kind==3 else -rng.uniform(.5,10.)
        x=np.array([epoch]+[rng.uniform(log(l),log(h)) for l,h in bounds])
        f=np.empty(n)
        evaluate(kind,x,z,a,tables(),f)
        amp=1.
    err=np.hypot(.035*f,rng.uniform(.015,.06,n)*max(f))
    a[:,2]=rng.normal(f,err)
    a[:,3]=err
    return a,z,physical(kind,x,amp,z),f


def solve(kind,z,a,scale=1.,jitter=None,refine=False):
    obs=a.copy()
    peak=max(a[:,2])
    obs[:,3]=1/(a[:,3]**2+(.04*peak)**2)
    init,lo,hi,step=setup(kind,a[a[:,2].argmax(),0],z,peak)
    if jitter is not None:
        init=np.clip(init+jitter.normal(size=init.shape)*step,lo,hi)
    routine=robust_search if refine else search
    x,obj,chi,amp,f=routine(kind,z,obs,tables(),init,lo,hi,step,float(scale))
    params=physical(kind,x,amp,z)
    assert np.isfinite(list(params.values())).all() and np.isfinite(f).all()
    return params,obj,chi,f,((x-lo<.001)|(hi-x<.001)).any()


def validate(index,real=None,refine=False):
    rng=np.random.default_rng(58001+index)
    if real is None:
        k=(index//2)%4
        n=COUNTS[index%2]
        a,z,true,signal=simulate(k,n,rng)
        kind='sim'
        ident=str(index)
        models=[k]
    else:
        ident,a,z=real
        n=len(a)
        kind='data'
        models=range(4)
    result=[]
    for assisted in [False,True]:
        zz=z if assisted else -1.
        for k in models:
            p,s,chi,f,pinned=solve(k,zz,a,refine=refine)
            weak=solve(k,zz,a,.25,refine=refine)
            strong=solve(k,zz,a,4.,refine=refine)
            starts=[solve(k,zz,a,jitter=rng,refine=refine) for j in range(3)]
            trial=[v[1] for v in starts]
            improved=(s-min(trial))/max(s,1.e-8)
            scale=max(a[:,2])
            base=dict(source=kind,parent=ident,model=MODELS[k],n=n,sparse=n<14,zmode='fixed' if assisted else 'free',
                pinned=int(pinned),chi=chi/n,objective=s/n,best_gain=max(0,improved),
                prior_rms=max(np.sqrt(np.mean((v[3]-f)**2))/scale for v in [weak,strong]),
                init_rms=np.median([np.sqrt(np.mean((v[3]-f)**2))/scale for v in starts]))
            if real is None:
                base['signal_rms']=np.sqrt(np.mean((signal-f)**2))/max(signal)
                # Minimum BIC-like penalized loss is a diagnostic, not the ML decision.
                losses=[(s if k==j else solve(j,zz,a,refine=refine)[1])+(len(NAMES[j])+int(j==0)+int(not assisted))*log(n) for j in range(4)]
                base['preferred']=MODELS[np.argmin(losses)]
            noise=rng.normal(size=(DRAWS,len(a)))
            reps=[]
            # Simulation uses repeated samples of known truth. On data, perturb measured flux.
            for dev in noise:
                b=a.copy()
                b[:,2]=(signal if real is None else a[:,2])+dev*a[:,3]
                reps.append(solve(k,zz,b,refine=refine)[0])
            for key,value in p.items():
                if assisted and key=='z':
                    continue
                arr=np.array([q[key] for q in reps])
                lo,med,hi=np.quantile(arr,[.16,.5,.84])
                linear=key in ['epoch','x1','colour','z']
                def diff(v,u):
                    return v-u if linear else np.log10(max(1e-28,v)/max(1e-28,u))
                r=dict(**base,parameter=key,units='natural' if linear else 'dex',value=value,
                     q16=lo,q50=med,q84=hi,noise_width=.5*diff(hi,lo),
                     prior_delta=max(abs(diff(v[0][key],value)) for v in [weak,strong]),
                     weak=weak[0][key],strong=strong[0][key],start_delta=np.median([abs(diff(v[0][key],value)) for v in starts]))
                if real is None:
                    truth=true[key]
                    r.update(truth=truth,error=diff(value,truth),abs_error=abs(diff(value,truth)),
                             # Does an interval for this noisy fit, using replicate errors, cover the truth?
                             within_noise=abs(diff(value,truth))<=.5*diff(hi,lo),
                             scatter_bias=diff(med,truth))
                result.append(r)
    return result


def sample():
    p,c=meta()
    p=p.query("survey=='ZTF' and status=='train' and z==z").copy()
    # Select cadences before examining fit diagnostics, with sparse events represented equally.
    out=[]
    for _,q in p.groupby(p.n.lt(14)):
        for k,row in q.sample(48,random_state=8).iterrows():
            a=c[k].copy()
            a[:,0]-=a[0,0]
            a[:,2:]*=10**(.4*(23.90006562228223-27.5+np.array([row.ext0,row.ext1])[a[:,1].astype(int),None]))
            out.append((k,a,row.z))
    return out


def run(refine=False):
    sims=512
    examples=sample()
    with Parallel(n_jobs=4,batch_size=3) as pool:
        r=pool(delayed(validate)(i,refine=refine) for i in range(sims))
        print('synthetic complete',flush=True)
        r+=pool(delayed(validate)(sims+i,item,refine) for i,item in enumerate(examples))
    d=pd.DataFrame(sum(r,[]))
    tag='refined_' if refine else ''
    d.to_csv(DEST/(tag+'parameters.csv.gz'),index=False)
    old=pd.read_parquet(CACHE/'90_base.parquet')
    for row in d[d.source.eq('data')&d.parameter.eq('epoch')].itertuples():
        col=('known_' if row.zmode=='fixed' else 'free_')+row.model+'_epoch'
        if not refine:
            assert np.isclose(row.value,old.loc[row.parent,col],rtol=0,atol=1e-9)
        else:
            assert row.objective<=np.expm1(old.loc[row.parent,col.replace('_epoch','_loss')])+1e-8
    one=d[d.parameter=='epoch'].copy()
    one['prefer_true']=one.preferred.eq(one.model).where(one.source.eq('sim'))
    one['improved10']=one.best_gain>.1
    q=one.groupby(['source','model','zmode','sparse']).agg(n=('parent','size'),pinned=('pinned','mean'),
        init_rms=('init_rms','median'),prior_rms=('prior_rms','median'),improved10=('improved10','mean'),
        signal_rms=('signal_rms','median'),prefer_true=('prefer_true','mean'))
    q.to_csv(DEST/(tag+'fit_stability.csv'))
    g=d.groupby(['source','model','parameter','zmode','sparse']).agg(n=('value','size'),median=('value','median'),
        bias=('error','median'),mae=('abs_error','median'),p90=('abs_error',lambda x:x.quantile(.9)),
        uncertainty=('noise_width','median'),init=('start_delta','median'),prior=('prior_delta','median'),
        within=('within_noise','mean'))
    g.to_csv(DEST/(tag+'recovery.csv'))
    print(q.round(4).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        import sys
        run('--refine' in sys.argv)

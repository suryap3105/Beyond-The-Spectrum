"""Pre-fit only. No external project reads or classifier imports."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib, subprocess, json, math
import numpy as np
import pandas as pd
from scipy.special import gammaln,softmax
from scipy.optimize import root,brentq

R=Path(__file__).resolve().parents[1]
OUT=R/'E'/'power'
REG='223e293690e9e547a6eefac2253dabbea65a4115'
def git(*a):return subprocess.check_output(['git','-C',str(R),*a])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(rev,path):
    assert git('show',rev+':'+path)==(R/path).read_bytes()
    return R/path
def wilson(x,n):
    z=1.959963984540054
    r=x/n
    h=z*np.sqrt(r*(1-r)/n+z*z/(4*n*n))
    return max(0.,(r+z*z/(2*n)-h)/(1+z*z/n)),min(1.,(r+z*z/(2*n)+h)/(1+z*z/n))
def logchoose(n,x):
    return gammaln(n+1)-gammaln(x+1)-gammaln(n-x+1)
def joint(k,m,I,q,g):
    x,y=np.indices((k+1,m+1))
    ax,ay=k*q,m*q+g
    mask=x+y<=I
    if abs(ay-m)<1e-9:mask &= y==m
    if abs(ax+ay-I)<1e-9:mask &= x+y==I
    a=np.array([x[mask]-ax,y[mask]-ay])
    l=logchoose(k,x[mask])+logchoose(m,y[mask])
    def prob(z):return softmax(l+z@a)
    if abs(ay-m)<1e-9 or abs(ax+ay-I)<1e-9:
        z=np.array([brentq(lambda u: a[0]@prob(np.array([u,0.])), -70,70),0.])
    else:
        z=np.log(np.array([ax/(k-ax),ay/(m-ay)]))
        if k+m>I:
            z=root(lambda v:a@prob(v),z,jac=lambda v:(a*prob(v))@a.T-np.outer(a@prob(v),a@prob(v)),tol=1e-11).x
    d=np.zeros_like(x,dtype=float)
    d[mask]=prob(z)
    err=np.max(np.abs(a@d[mask]))
    assert np.isclose(d.sum(),1.) and d.min()>=0 and err<1e-7
    if k+m<=I and ay<m-1e-9:
        assert np.allclose(d,np.outer(d.sum(axis=1),d.sum(axis=0)))
    fx=d.sum(axis=1)
    fy=np.cumsum(d/np.maximum(fx[:,None],1e-300),axis=1)
    fx=fx.cumsum()
    fx[-1]=1
    fy[:,-1]=1
    return fx,fy,err

def lowerpos(d,q):
    a=q*(d.shape[-1]-1)
    i=int(a)
    v=np.partition(d,[i,i+1],axis=-1)
    return ((1-(a-i))*v[:,i]+(a-i)*v[:,i+1])>0

def sim(k,r,b,pars,anchor,seed):
    N,I,p=anchor['N'],anchor['I'],anchor['p']
    B,S,M=pars['draws'],pars['years'],pars['trials']
    q=b*p/(1-p+b*p)
    ns=sorted(set([math.floor(k*r),math.ceil(k*r)]))
    top=min(min((k-s)*(1-q),I-(2*k-s)*q) for s in ns)
    assert top>=2
    gain=np.r_[np.arange(0.,top-1e-10,pars['step']),top]
    G=len(gain)
    rng=np.random.default_rng(seed)
    plans={}
    err=0
    for s in ns:
        j=[joint(k,k-s,I,q,g) for g in gain]
        err=max(err,max(z[2] for z in j))
        plans[s]=(np.array([z[0] for z in j]),np.array([z[1] for z in j]))
    idx=np.arange(G)
    passn=np.zeros(G,int)
    stats=np.zeros((3,G),int)
    empirical=np.zeros(G)
    undefined=np.zeros(G,int)
    offsets=np.arange(B,dtype=np.int32)[:,None]*N
    overlap=0
    for rep in range(M):
        tp=np.zeros((2,G,B),dtype=np.float32)
        rev=np.zeros((2,B),np.float32)
        den=np.zeros((G,B),np.float32)
        for season in range(S):
            s=ns[rng.integers(2)] if len(ns)==2 else ns[0]
            overlap+=s
            m=k-s
            u=m+k
            fx,fy=plans[s]
            x=(fx<rng.random()).sum(axis=1)
            y=(fy[idx,x]<rng.random()).sum(axis=1)
            assert (x+y<=I).all()
            lab=np.hstack((rng.permutation(k)<x[:,None],rng.permutation(m)<y[:,None],
                           rng.permutation(N-u)<(I-x-y)[:,None])).astype(np.float32)
            assert np.all(lab.sum(axis=1)==I)
            empirical+=y-lab[:,s:k].sum(axis=1)
            heads=[rng.permutation(k),rng.permutation(np.r_[0:s,k:u])]
            # Full paired multinomial via integer parent draws.
            ids=rng.integers(N,size=(B,N),dtype=np.int32)
            ids+=offsets
            w=np.bincount(ids.ravel(),minlength=B*N).reshape(B,N).astype(np.int16).T.copy()
            den+=lab@w.astype(np.float32)
            for a,h in enumerate(heads):
                ranks=np.r_[h,u:N,(np.arange(k,u) if a==0 else np.arange(s,k))]
                L=k+32
                while True:
                    ix=ranks[:L]
                    z=w[ix]
                    cs=np.cumsum(z,axis=0,dtype=np.int16)
                    if cs[-1].min()>=k:break
                    assert L<N
                    L=min(L+16,N)
                z[cs>k]=0
                rev[a]+=z.sum(axis=0)
                tp[a]+=lab[:,ix]@z.astype(np.float32)
        assert (tp<=rev[:,None]).all() and (tp<=den).all()
        okay=(den.min(axis=1)>0)&(rev.min()>0)
        undefined+=~okay
        # Convert integer counts to double before ratios.
        t0,t1=tp.astype(float)
        a,c=rev.astype(float)
        d=(t1*a-t0*c)/np.maximum(a*c,1.)
        den=np.maximum(den.astype(float),1.)
        tests=np.array([lowerpos(v,pars['lower']) for v in (100*d,d*(S*N)/den,(t1-t0)/den)])
        stats+=tests&okay
        passn+=tests.all(axis=0)&okay
    ok=np.logical_and.accumulate((passn/M>=pars['min_power'])[::-1])[::-1]
    rows=[]
    for i,g in enumerate(gain):
        lo,hi=wilson(passn[i],M)
        rows.append(dict(K=k,overlap=r,reference_odds_multiplier=b,expected_gain_per_season=g,
          reference_probability=q,ceiling=top,simulated_mean_gain=empirical[i]/(S*M),
          simulated_overlap=overlap/(S*M*k),trials=M,successes=int(passn[i]),power=passn[i]/M,
          mc_low=lo,mc_high=hi,undefined_trials=undefined[i],yield_pass=stats[0,i],
          enrichment_pass=stats[1,i],recall_pass=stats[2,i],first_sustained_80=bool(ok[i] and i==np.argmax(ok)),
          maximum_moment_error=err,finite_constraint=2*k-min(ns)>I))
    return rows
def main():
    if not __debug__:raise RuntimeError('Assertions required')
    pars=json.loads(pin(REG,'E_POWER.json').read_bytes())
    pin(REG,'E_POWER.md')
    head=git('rev-parse','HEAD').decode().strip()
    pin(head,'E/power.py')
    F=pars['gate_F']
    assert sha(pin(F,'F_CONFIG.json'))==pars['F_config']
    receipt=json.loads(pin(F,'F/artifacts/power_receipt.json').read_bytes())
    assert json.loads(pin(F,'F/corrected/confirmation.json').read_bytes())['ztf_power_membership_unchanged']
    base=pd.read_csv(pin(F,'F/artifacts/power_grid.csv'))
    base['K']=10
    base['overlap']=base.shared/10
    anchor=receipt['anchor']
    assert anchor['n']==476 and anchor['Ibc']==80
    OUT.mkdir(exist_ok=False)
    args=[(k,r,b) for k in pars['K'] for r,b in pars['scenarios']]
    streams=np.random.SeedSequence(pars['seed']).spawn(len(args))
    results=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(sim,k,r,b,pars,anchor,streams[i]) for i,(k,r,b) in enumerate(args)]
        for future in as_completed(futures):
            results.extend(future.result())
            print('completed',args[futures.index(future)],flush=True)
    tab=pd.DataFrame(results).sort_values(['K','overlap','reference_odds_multiplier','expected_gain_per_season'])
    tab.to_csv(OUT/'expanded.csv',index=False,lineterminator='\n')
    allrows=pd.concat([base,tab],ignore_index=True)
    focused=allrows[allrows.expected_gain_per_season.eq(2.)]
    focused.to_csv(OUT/'plus_two.csv',index=False,lineterminator='\n')
    central=focused[focused.overlap.eq(.5)&focused.reference_odds_multiplier.eq(2)].sort_values('K')
    assert central.K.tolist()==[10,25,50]
    ks=central.loc[central.power.ge(.8),'K']
    decision=dict(preregistration=REG,implementation=head,config=sha(R/'E_POWER.json'),
        selected_K=int(ks.min()) if len(ks) else None,analysis='estimation' if not len(ks) else 'registered paired test',
        draws=pars['draws'],trials=pars['trials'],outputs={f.name:sha(f) for f in OUT.glob('*.csv')})
    (OUT/'choice.json').write_bytes((json.dumps(decision,indent=2)+'\n').encode())
    print(central[['K','power','mc_low','mc_high']].to_string(index=False),flush=True)
if __name__=='__main__':main()

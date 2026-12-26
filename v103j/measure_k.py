"""Measure signed flux changes without requiring a second paired detection. No role or outcome access."""
from base_k import *
def joint(d,ebv):
    # First twenty days from discovery. Local flux lines, independent scales, shared reference time.
    x=d[d[:,0]-d[0,0]<=20].copy();x[:,0]-=d[0,0];a=[x[x[:,1]==b] for b in [0,1]]
    both=all(len(q)>=2 and np.ptp(q[:,0])>=2 for q in a)
    lo=max(q[0,0] for q in a) if both else 0.
    hi=min(q[-1,0] for q in a) if both else 0.
    overlap=hi-lo
    out=dict(overlap=max(0,overlap));vals=[]
    for b,q in enumerate(a):
        if len(q)<2 or np.ptp(q[:,0])<2:continue
        t,_,f,e=q.T;t0=.5*(lo+hi) if overlap>=2 else .5*(t[0]+t[-1])
        # Add a 3% scatter floor. Downweight the correlation between same-night samples.
        _,i,n=np.unique(np.floor(t+d[0,0]),return_inverse=True,return_counts=True)
        if len(n)<2:continue
        e=np.hypot(e,.03*np.abs(f))*np.sqrt(n[i])
        A=np.column_stack([np.ones(len(t)),t-t0])/e[:,None]
        inv=np.linalg.inv(A.T@A);beta=inv@A.T@(f/e)
        err=f/e-A@beta;cov=inv*max(1.,err@err/max(1,len(t)-2))
        u,v=beta
        if u<3*np.sqrt(cov[0,0]):continue
        # Delta method for magnitude, magnitude rate and their covariance.
        L=2.5/np.log(10);jac=L*np.array([[-1/u,0],[v/u**2,-1/u]])
        V=jac@cov@jac.T
        mag=27.5-L*np.log(u)-[3.30,2.29][b]*ebv
        rate=-L*v/u;sig=np.sqrt(V[1,1]);s='gr'[b]
        out['s_'+s]=rate;out['se_'+s]=sig
        vals.append((mag,rate,V))
    if len(vals)==2 and overlap>=2:
        m,g,W=vals[0];n,r,U=vals[1];C=W+U
        out.update(j_color=m-n,j_cerr=np.sqrt(C[0,0]),j_rate=g-r,j_err=np.sqrt(C[1,1]),j_cov=C[0,1])
    return out
def recovery(x):
    for a,r,s,prior in [('evo','dc','err_dc',.03),('evol','j_rate','j_err',.03),('g','s_g','se_g',.07),('r','s_r','se_r',.07),('col','c0','e0',.4),('hue','j_color','j_cerr',.4)]:
        x['w_'+a]=prior**2/(prior**2+x[s]**2)
        x['r_'+a]=x[r]*x['w_'+a]
    x['rate_ok']=x.err_dc.le(.015)
    x['rate_strong']=x.dc_snr.abs().ge(2)
    x['rate_any']=x.dc.notna()
    x['rate_cut']=x.dc.where(x.rate_ok)
    x['rate_sig']=x.dc.where(x.rate_strong)
    return x
def perturb(d,rng,typ):
    # Trigger fixed. Trial measurements inherit the parent identity. Never append points.
    q=d.copy()
    if typ in ('degrade','weather'):
        # Survey error per measurement anchors sky + source noise. Add shared calibration shift per band.
        for b in [0,1]:
            u=(q[:,1]==b)&(np.arange(len(q))>0);f,e=q[u,2:].T
            factor=rng.uniform(.45,1.1);more=np.hypot(factor*e,.015*np.abs(f))
            q[u,2]=f*(1+rng.normal(0,.012))+rng.normal(size=len(e))*more
            q[u,3]=np.sqrt(e**2+more**2+(.012*f)**2)
    if typ=='weather' and len(q)>1:
        nights=np.floor(q[:,0]);target=rng.choice(nights[1:])
        keep=(nights!=target)&(rng.random(len(q))>.12);keep[0]=True;q=q[keep]
    if typ=='missing' and len(q)>1:
        keep=(q[:,1]!=rng.integers(2))|(rng.random(len(q))>.35);keep[0]=True;q=q[keep]
    return q
def run():
    lock();h,y,sp,ref=load()
    data=joblib.load(J/'views.joblib')
    c=j.csv('colors');c=c[c.arm.isin(ARMS)].set_index(['oid','arm'])
    rows=[];rng=np.random.default_rng(103018)
    for i,o in enumerate(h.index):
        e=h.at[o,'MWEBV'];v=data[o];memo={}
        for arm in (ARMS if sp[i] else ['H'])+['degrade','weather','missing']:
            d=v[arm] if arm in v else perturb(v['H'],rng,arm)
            if d.tobytes() not in memo:memo[d.tobytes()]=joint(d,e)
            a=c.loc[(o,arm)].to_dict() if arm in v else features(d,e)
            a.pop('sparse',None)
            rows.append(dict(oid=o,arm=arm,**a,**memo[d.tobytes()]))
        if i%1000==0:print(i,flush=True)
    x=recovery(pd.DataFrame(rows));assert not x.duplicated(['oid','arm']).any()
    table(x,'features')
    v=x[x.arm=='H'].set_index('oid').loc[h.index];v['precise_joint']=v.j_err<=.015
    print(v.groupby([sp,y])[['dc','j_rate','s_g','s_r']].count())
    print(v.groupby([sp,y])[['rate_ok','rate_strong','precise_joint']].sum())
if __name__=='__main__':run()

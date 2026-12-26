"""Independent grey diffusion + blackbody approximation. All fits diagnostic."""
from base_j import *
from scipy.stats import qmc
from scipy.special import softmax
from sklearn.mixture import GaussianMixture
from benchmark_j import stats
from views_j import ARMS
from functools import lru_cache
GMA=1.98847e33;C=2.99792458e10
@lru_cache(None)
def bank(seed):
    u=qmc.Sobol(6,scramble=True,seed=seed).random_base2(12).T
    fn=.01*5000**u[0];m=.01*3000**u[1];v=2000*20**u[2];age=.2+29.8*u[3]
    td=np.sqrt(2*.1*GMA*m/(13.7*C*v*1e5))/86400
    t=np.arange(123.)[:,None]+age
    end=np.minimum((t/td)**2,25.)
    lum=np.zeros_like(t)
    nodes,weights0=np.polynomial.legendre.leggauss(20)
    for a,b in zip(nodes,weights0):
        y=.5*end*(a+1);t0=np.sqrt(np.maximum(t**2-y*td**2,0))
        lum+=.5*end*b*np.exp(-y)*(3.22e10*np.exp(-t0/8.8)+6.8e9*np.exp(-t0/111.3))
    lum*=GMA*fn*m
    T=np.maximum(3000,(lum/(4*np.pi*5.6704e-5*(v*1e5*t*86400)**2))**.25)
    r2=lum/(4*np.pi*5.6704e-5*T**4)
    return np.column_stack([np.log10(fn),np.log10(v),np.log10(m),np.log10(td),age]),.004+.15*u[4],-.25*np.log(1-.98*u[5]),T,r2
def fit(d,e,known=None,seed=380):
    x,z,av,T,r2=bank(seed)
    if known is not None:z=np.full_like(z,known)
    dl=3.08567758e24*299792.458/70.*z*(1+.775*z-.274*z*z)
    i=np.arange(len(x));l=np.zeros(len(x))
    factors=[]
    for w,a,b in [(4722,3.30,1.19),(6339,2.29,.87)]:
        nu=(1+z)*C/(w*1e-8)
        amp=(1+z)*np.pi*2*6.62607e-27*nu**3/C**2/dl**2/(3631e-23*1e-11)*10**(-.4*(a*e+b*av))
        factors.append((4.79924e-11*nu,amp))
    for t,b,f,err in d:
        phase=(t-d[0,0])/(1+z);k=phase.astype(int);a=phase-k
        nu,amp=factors[int(b)]
        def at(j):return r2[j,i]/np.expm1(nu/T[j,i])
        mu=amp*((1-a)*at(k)+a*at(k+1))
        # 20% model scatter, robust Student-t likelihood.
        var=err**2+(.20*mu)**2
        l+=-.5*np.log(var)-2.5*np.log1p((mu-f)**2/(4*var))
    w=softmax(l);mean=w@x;sig=np.sqrt(np.maximum(0,w@(x*x)-mean**2))
    keys=['lfni','lv','lm','ld','age']
    return {**dict(zip(keys,mean)),**dict(zip(['sd_'+k for k in keys],sig)), 'ess':1/(w@w),'z_mean':w@z,'av':w@av,'unphysical':w@(x[:,0]>0)}
def main():
    lock();h,y,sp,_=load();z=csv('redshift').set_index('oid').loc[h.index]
    views=joblib.load(D/'views.joblib');rows=[];trial=[]
    for j,o in enumerate(h.index):
        v=views[o];e=h.at[o,'MWEBV'];memo={}
        for arm in ['H','day1','day3','direct','pair','mono','noise','thin_r','thin_g','packet']:
            if arm not in v:continue
            d=v[arm];key=d.tobytes()
            if key not in memo:memo[key]=fit(d,e)
            rows.append(dict(oid=o,arm=arm,**memo[key]))
        if sp[j] and j%5==0:
            trial.append(dict(oid=o,**fit(v['H'],e,seed=381)))
        if j%500==0:print('Unknown z',j,flush=True)
    table(rows,'grid');table(trial,'grid_repeat')
    oracle=[]
    for j,o in enumerate(h.index):
        if y[j]==1 or not np.isfinite(z.at[o,'z']):continue
        v=views[o];d=v['H'] if sp[j] else v['dense']
        if not sp[j] and min(sum((d[:,1]==b)&(d[:,2]>=3*d[:,3])) for b in range(2))<5:continue
        oracle.append(dict(oid=o,arm='sparse' if sp[j] else 'well',y=int(y[j]==2),fold=h.at[o,'fold'],**fit(d,h.at[o,'MWEBV'],z.at[o,'z'])))
    a=table(oracle,'oracle');checks=[]
    for name,g in a.groupby('arm'):
        for cols in [['lfni'],['lv'],['lm'],['ld'],['lfni','lv'],['lfni','lv','lm'],['lfni','lv','ld']]:
            x=g[cols].to_numpy();t=g.y.to_numpy();s=np.zeros(len(t))
            for k in range(5):
                train=g.oid.isin(h.index[roles(h,k)[0]]).to_numpy();test=g.fold.to_numpy()==k
                m=GaussianMixture(2,n_init=5,random_state=18).fit(x[train])
                p=m.predict_proba(x[train])[:,1];c=int(p[t[train]==1].mean()>p[t[train]==0].mean())
                s[test]=m.predict_proba(x[test])[:,c]
            checks.append(dict(arm=name,cols='_'.join(cols),**stats(t,s)))
    print(table(checks,'oracle_metrics').to_string(index=False))
if __name__=='__main__':main()

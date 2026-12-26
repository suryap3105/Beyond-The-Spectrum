"""Deterministic light-curve fits. Units are rest days, cgs, solar masses and microJy."""
import numpy as np
from functools import lru_cache
from surfaces import PATH
from numba import njit
from math import log,exp,sqrt,expm1,pi
from itertools import combinations

MS=1.98847e33
DAY=86400.
C=2.99792458e10
SIG=5.670374419e-5
MODELS=('salt','arn','plateau','cool')
NAMES=[['epoch','x1','colour'],['epoch','mass','v','fni'],
       ['epoch','mass','energy','radius','mni','fade'],['epoch','mass','v','fni','lshock','width']]
# epoch in observer days relative to first detection. Non-SALT parameters after epoch use natural logs.
@lru_cache(None)
def tables():
    with np.load(PATH) as a:
        return a['salt'],a['bb'],a['heat']


@njit(cache=True)
def dl(z):
    # Flat Lambda-CDM, H0=70, Omega_m=0.3, 8-point composite Simpson
    r=0.
    for j in range(9):
        r+=(1 if j==0 or j==8 else 2+j%2*2)/sqrt(.3*(1+z*j/8)**3+.7)
    return r*z/24*(1+z)*4282.7494*3.085677581491367e24


@njit(cache=True)
def salt_flux(a,b,z,t,x,c):
    if t < -20:
        return 0.
    # Model domain ends at +50. Apply a continuous exponential tail only after that.
    tt=min(140.,2*(t+20))
    i=min(99,int(z*200))
    j=min(29,int(c*20+10))
    k=min(139,int(tt))
    u,v,w=z*200-i,c*20+10-j,tt-k
    s=0.
    for l in range(2):
        for m in range(2):
            h=(u if l else 1-u)*(v if m else 1-v)
            f=a[b,i+l,j+m]
            s+=h*((1-w)*(f[0,k]+x*f[1,k])+w*(f[0,k+1]+x*f[1,k+1]))
    return max(0.,s)*(exp(-(t-50)/37.) if t>50 else 1.)


@njit(cache=True)
def radio(a,t,td):
    t=min(800.,4*t)
    y=min(480.,max(0.,4*(td-1)))
    i,j=min(799,int(t)),min(479,int(y))
    u,v=t-i,y-j
    return (1-v)*((1-u)*a[j,i]+u*a[j,i+1])+v*((1-u)*a[j+1,i]+u*a[j+1,i+1])


@njit(cache=True)
def thermal(bb,b,L,r,floor,z,d):
    if L<=0. or r<=0.:
        return 0.
    t=sqrt(sqrt(L/(4*pi*SIG*r*r)))
    if t<floor:
        r*=(t/floor)**2
        t=floor
    y=min(2500.,max(0.,log(t/(1+z)/800.)*2500/log(250.)))
    j=min(2499,int(y))
    return (bb[b,j]+(y-j)*(bb[b,j+1]-bb[b,j]))*(r/d)**2*(1+z)**4


@njit(cache=True)
def evaluate(kind,x,z,obs,tab,pred,prior_scale=1.):
    salt,bb,heat=tab
    if z<0:
        z=exp(x[-1])
    d=dl(z)
    time=x[0]
    prior=0.
    v=td=rad=mni=lp=tp=fade=shock=width=tg2=0.
    if kind==0:
        prior=(x[1]/2.0)**2+(x[2]/.32)**2
    elif kind==2:
        m,E,R,mni,fade=exp(x[1]),exp(x[2]),exp(x[3]),exp(x[4]),exp(x[5])
        # Popov scalings at fixed kappa=0.34, T_rec=6000 K.
        v=sqrt(10*E*1.e51/(3*m*MS))
        rad=R*6.957e10
        lp=1.26e42*E**(5/6)*(R/500)**(2/3)*(m/10)**(-.5)
        tp=99.*(m/10)**.5*(R/500)**(1/6)*E**(-1/6)
        prior=(log(m/10)/.63)**2+(log(E)/1.1)**2+(log(R/500)/1.)**2+(log(mni/.04)/1.6)**2+(fade/2)**2
    else:
        m,v,fni=exp(x[1]),exp(x[2])*1e5,exp(x[3])
        mni=m*fni
        td=sqrt(.2*m*MS/(13.7*C*v))/DAY
        tg2=3*.027*m*MS/(4*pi*(v*DAY)**2)
        prior=(log(m/2.5)/1.)**2+(log(v/1.e9)/.7)**2+(log(fni/.06)/1.5)**2
        if kind==3:
            shock,width=exp(x[4])*1e42,exp(x[5])
            prior+=(log(shock/3e42)/1.6)**2+(log(width/3.)/1.)**2
    aa=ab=0.
    for i in range(len(obs)):
        t=(obs[i,0]-time)/(1+z)
        b=int(obs[i,1])
        f=0.
        if kind==0:
            f=salt_flux(salt,b,z,t,x[1],x[2])
            aa+=obs[i,3]*f*f
            ab+=obs[i,3]*f*obs[i,2]
        elif t>0:
            if kind==2:
                # Plateau, early expansion/cooling and a smooth switch to Co-powered tail.
                s=1/(1+exp((t-tp)/5.))
                L=lp*(1+2.2*exp(-t/5.))*exp(-fade*t/100)*s
                L+=mni*1.45e43*exp(-t/111.3)*(1-s)
                f=thermal(bb,b,L,rad+v*t*DAY,4400.+1550.*s,z,d)
            else:
                L=mni*radio(heat,t,td)*(-expm1(-tg2/t**2))
                f=thermal(bb,b,L,v*t*DAY,3500.,z,d)
                if kind==3:
                    # Shock emission of a low-mass extended envelope with expansion time 0.3 d.
                    L=shock*exp(-t*(t+.6)/(2*width**2))
                    f+=thermal(bb,b,L,1.5*v*(t+.3)*DAY,4500.,z,d)
        pred[i]=f
    amp=max(0.,ab/max(aa,1e-50)) if kind==0 else 1.
    chi=0.
    for i in range(len(obs)):
        pred[i]*=amp
        chi+=obs[i,3]*(pred[i]-obs[i,2])**2
    return chi+prior_scale*prior,chi,amp


@njit(cache=True)
def search(kind,z,obs,tab,init,lower,upper,step,prior_scale=1.):
    # Bounded multi-start direct search. Keep independent starts and return lowest penalized loss.
    pred=np.zeros(len(obs))
    best=1.e100
    pos=init[0].copy()
    for n in range(len(init)):
        x=init[n].copy()
        move=step.copy()
        score=evaluate(kind,x,z,obs,tab,pred,prior_scale)[0]
        for sweep in range(30):
            orig=x.copy()
            old=score
            for k in range(len(x)):
                save=x[k]
                choose=save
                for side in (-1,1):
                    x[k]=max(lower[k],min(upper[k],save+side*move[k]))
                    if x[k]!=save:
                        loss=evaluate(kind,x,z,obs,tab,pred,prior_scale)[0]
                        if loss<score:
                            score,choose=loss,x[k]
                x[k]=choose
            if old-score<1.e-5*(1+score) or sweep%4==3:
                move*=.55
            else:
                trial=np.minimum(upper,np.maximum(lower,2*x-orig))
                loss=evaluate(kind,trial,z,obs,tab,pred,prior_scale)[0]
                if loss<score:
                    x,score=trial,loss
            if move[0]<.025:
                break
        if score<best:
            best,pos=score,x.copy()
    val,chi,amp=evaluate(kind,pos,z,obs,tab,pred,prior_scale)
    return pos,val,chi,amp,pred


def setup(kind,tp,z,peak):
    if kind==0:
        lo,hi=[-32,-4,-.5],[22,4,1.]
        starts=[[tp-1,0,0],[tp-7,-1,.22],[tp+3,1,0],[-6,-1.5,.1]]
        step=[4,.9,.1]
    elif kind==2:
        lo,hi=[-55,2,.09,60,.001,.01],[-.05,25,8,2000,.45,5.]
        starts=[[-4,10,1,500,.05,.45],[-12,5,1.5,330,.08,1.6],[-1,12,.6,600,.03,.2]]
        step=[3,.32,.39,.35,.55,.55]
    else:
        lo,hi=[-50,.24,2200,.002],[-.05,18,42000,.95]
        starts=[[tp-16,2.4,11000,.08],[-3,1.1,14500,.14],[-13,4,7700,.03],[-22,2.5,12000,.12]]
        step=[3,.31,.22,.41]
        if kind==3:
            lo+=[.08,.5]
            hi+=[80,14]
            starts=[s+[l,w] for s,l,w in zip(starts,[3,8,1,5],[3,2,6,7])]
            starts[-1][0]=-.8
            step+=[.45,.32]
    if z<0:
        # A crude brightness-based initialization. No catalogue information enters this path.
        z0=np.clip((.075 if kind==0 else .035)*np.sqrt(150/peak),.002,.32)
        for i,row in enumerate(starts):
            row.append(z0*[1,.65,1.4,1.][i])
        lo.append(.0005)
        hi.append(.5)
        step.append(.23)
    q=np.array([lo,hi]+starts,dtype=float)
    start=3 if kind==0 else 1
    q[:,start:]=np.log(q[:,start:])
    return np.clip(q[2:],q[0],q[1]),q[0],q[1],np.array(step,float)


@njit(cache=True)
def polish(kind,z,obs,tab,x,lower,upper,step,prior_scale):
    """Bounded Nelder-Mead, retaining the incumbent. Handle correlations in diffusion fits."""
    n=len(x)
    pred=np.empty(len(obs))
    simplex=np.empty((n+1,n))
    losses=np.empty(n+1)
    for i in range(n+1):
        v=x.copy()
        if i<n:
            shift=.35*step[i]
            v[i]+=shift if v[i]+shift<upper[i] else -shift
        simplex[i]=v
        losses[i]=evaluate(kind,v,z,obs,tab,pred,prior_scale)[0]
    for j in range(320):
        idx=np.argsort(losses)
        best,worst=idx[0],idx[-1]
        if losses[worst]-losses[best]<1.e-8*(1+losses[best]):
            break
        center=np.zeros(n)
        for i in range(n):
            center+=simplex[idx[i]]
        center/=n
        dx=center-simplex[worst]
        v=np.clip(center+dx,lower,upper)
        r=evaluate(kind,v,z,obs,tab,pred,prior_scale)[0]
        if r<losses[best]:
            w=np.clip(center+2.*dx,lower,upper)
            s=evaluate(kind,w,z,obs,tab,pred,prior_scale)[0]
            if s<r:
                v,r=w,s
        elif r>=losses[idx[-2]]:
            w=np.clip(center+(.5 if r<losses[worst] else -.5)*dx,lower,upper)
            s=evaluate(kind,w,z,obs,tab,pred,prior_scale)[0]
            if s<min(r,losses[worst]):
                v,r=w,s
            else:
                for i in range(1,n+1):
                    k=idx[i]
                    simplex[k]=.5*(simplex[k]+simplex[best])
                    losses[k]=evaluate(kind,simplex[k],z,obs,tab,pred,prior_scale)[0]
                continue
        simplex[worst]=v
        losses[worst]=r
    v=simplex[losses.argmin()].copy()
    obj,chi,amp=evaluate(kind,v,z,obs,tab,pred,prior_scale)
    return v,obj,chi,amp,pred


def robust_search(kind,z,obs,tab,init,lower,upper,step,prior_scale=1.):
    # Two deterministic searches. Retain the baseline objective as an upper bound.
    other=np.clip(init+np.sin(1.37+np.arange(init.size).reshape(init.shape)*2.31)*step,lower,upper)
    fits=[]
    for starts in (init,other):
        fit=search(kind,z,obs,tab,starts,lower,upper,step,prior_scale)
        fine=polish(kind,z,obs,tab,fit[0],lower,upper,step,prior_scale)
        assert fine[1]<=fit[1]+1e-9
        fits.append(fine)
    return min(fits,key=lambda r:r[1])


def fit_lightcurve(visits,survey,ext,z=None,zp=None,refine=False):
    if survey not in ('ZTF','ATLAS'):
        raise ValueError('Unknown survey')
    z=float(z) if z is not None and .0001<=z<=.5 else -1.
    zp=(27.5 if survey=='ZTF' else 23.9) if zp is None else zp
    a=np.asarray(visits,float)
    if a.ndim!=2 or a.shape[1]!=4 or not len(a) or not np.isfinite(a).all() or (a[:,3]<=0).any() or not np.isin(a[:,1],[0,1]).all() or max(a[:,2])<=0:
        raise ValueError('Supply finite two-band photometry, positive errors and at least one detection')
    if np.shape(ext)!=(2,) or not np.isfinite(ext).all():
        raise ValueError('Expected foreground extinction for two filters')
    a=a[np.argsort(a[:,0],kind='stable')].copy()
    a[:,0]-=a[0,0]
    a[:,2:]*=10**(.4*(23.90006562228223-zp+np.asarray(ext)[a[:,1].astype(int),None]))
    if survey=='ATLAS':
        a[:,1]+=2
    peak=a[:,2].max()
    tp=a[a[:,2].argmax(),0]
    err=a[:,3].copy()
    a[:,3]=1/(err**2+(.04*peak)**2)
    out={}
    for k,name in enumerate(MODELS):
        init,lo,hi,step=setup(k,tp,z,peak)
        routine=robust_search if refine else search
        x,cost,chi,amp,f=routine(k,z,a,tables(),init,lo,hi,step)
        pre=name+'_'
        for j,key in enumerate(NAMES[k]):
            out[pre+key]=x[j] if j==0 or k==0 else exp(x[j])
        zz=z if z>0 else exp(x[-1])
        out[pre+'z']=zz
        if k==0:
            out['salt_x0']=amp
            out['salt_tail']=np.mean(a[:,0]>x[0]+50*(1+zz))
            out['salt_standard']=10.635-2.5*np.log10(max(amp,1.e-20))+.14*x[1]-3.1*x[2]-25-5*np.log10(dl(zz)/3.085677581491367e24)
        if k in (1,3):
            out[pre+'mni']=exp(x[1]+x[3])
            out[pre+'td']=sqrt(.2*exp(x[1])*MS/(13.7*C*exp(x[2])*1.e5))/DAY
        residual=(a[:,2]-f)/peak
        out[pre+'pinned']=np.sum((x-lo<.001)|(hi-x<.001))
        out[pre+'loss']=np.log1p(cost/len(a))
        out[pre+'chi']=np.log1p(chi/len(a))
        out[pre+'raw']=np.log1p(np.mean(((a[:,2]-f)/err)**2))
        out[pre+'mae']=np.mean(abs(residual))
        out[pre+'first']=residual[0]
        out[pre+'last']=residual[-1]
        for b in (0,1):
            m=a[:,1]%2==b
            out[pre+'bias'+str(b)]=residual[m].mean() if m.any() else np.nan
    for u,v in combinations(MODELS,2):
        for col in ('loss','chi','raw'):
            out[u+'_'+v+'_'+col]=out[u+'_'+col]-out[v+'_'+col]
        out[u+'_'+v+'_logratio']=log((.01+expm1(out[u+'_chi']))/(.01+expm1(out[v+'_chi'])))
    out['cool_gain']=out['arn_loss']-out['cool_loss']
    out['cool_excess']=out['arn_first']-out['cool_first']
    out['clock_offset']=out['salt_epoch']-out['arn_epoch']
    out['z_gap']=out['salt_z']-out['arn_z']
    return out

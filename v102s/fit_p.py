"""Constrained, two-band, class-independent flux reconstruction. Profile weights are sensitivity weights."""
import numpy as np
import math
from scipy.stats import qmc
from numba import njit
# Deterministic shape quadrature. Timing is relative to first detection, observer days.
def bank(seed=102610,n=10):
    u=qmc.Sobol(8,scramble=True,seed=seed).random_base2(n)
    age=.25+49.75*u[:,0]**1.45
    rise=7+29*u[:,1]
    lag=-6+10*u[:,2]
    tr=10*9**u[:,3]
    return np.column_stack((age,rise,lag,tr,tr*(.42+u[:,4]*.88),1+2*u[:,5],.34*np.maximum(0,2*u[:,6]-1),18+12*u[:,7]))
@njit(cache=True)
def curve(theta,t,b):
    age,rise,lag,tr,tg,p,amp,center=theta
    x=t+age
    if x<=0:return 0.
    r=rise if b==1 else max(3.,rise+lag)
    u=x-r
    if u<=0:
        s=x/r
        return s**p*(1+p*(1-s))
    fade=math.exp(-(u+3*math.expm1(-u/3))/(tr if b==1 else tg))
    if b==1 and amp>0:
        fade+=amp*(1-math.exp(-u/4))**2*math.exp(-.5*((u-center)/6)**2)
    return fade
@njit(cache=True)
def upper(x):
    # Negative log CDF and inverse Mills ratio for upper censoring. Tail expansion prevents underflow.
    if x<-10:
        r=-x-1/x+2/x**3
        return .5*x*x+.9189385332046727+math.log(r),r
    prob=.5*math.erfc(-x/math.sqrt(2))
    return -math.log(prob),.3989422804014327*math.exp(-.5*x*x)/prob
@njit(cache=True)
def optimize(a,h,vals,m):
    # Convex scalar profile in nonnegative amplitude, with soft upper constraints.
    x=a
    for j in range(5):
        g=h*(x-a);hh=h;cost=0.
        for i in range(m):
            z=5.-x*vals[i]
            l,r=upper(z)
            cost+=l
            g+=r*vals[i]
            hh+=r*(r+z)*vals[i]**2
        if j==4 or abs(g)<=1.e-5*math.sqrt(hh):break
        x=max(0.,x-g/hh)
    return x,hh,cost+.5*h*(x-a)**2
@njit(cache=True,nogil=True)
def fit(d,lim,grid,test_time,test_band):
    peak=np.zeros(2)
    for t,b,f,e in d:peak[int(b)]=max(peak[int(b)],f)
    ivar=np.empty(len(d));chi=0.
    for i in range(len(d)):
        t,b,f,e=d[i]
        ivar[i]=1./(e*e+(.09*peak[int(b)])**2)
        chi+=ivar[i]*f*f
    bank_out=np.zeros((2,len(grid),9))
    vals=np.empty((2,len(lim)))
    for k in range(len(grid)):
        shape=grid[k]
        u=np.zeros(2);h=np.zeros(2);m=np.zeros(2,np.int64)
        for i in range(len(d)):
            t,b,f,e=d[i];ib=int(b)
            a=curve(shape,t,ib)
            u[ib]+=ivar[i]*a*f;h[ib]+=ivar[i]*a*a
        for i in range(len(lim)):
            t,b,f=lim[i]
            if t+shape[0]<=0.:continue
            ib=int(b)
            vals[ib,m[ib]]=5.*curve(shape,t,ib)/f
            m[ib]+=1
        for b in range(2):
            if h[b]<=1e-22:continue
            # A broad half-normal scale regularizes grossly extrapolated peaks.
            h[b]+=1/(4*max(peak[b],1.))**2
            a=u[b]/h[b]
            x=max(0.,a);hh=h[b];extra=0.
            for mode in range(2):
                if mode and m[b]:x,hh,extra=optimize(a,h[b],vals[b],m[b])
                if mode==0 or m[b]==0:extra=.5*h[b]*(x-a)**2
                z=bank_out[mode,k]
                z[0]+=.5*a*u[b]-extra
                z[1+b]=x
                z[3+b]=1/hh
                z[5]+=2*x*u[b]-x*x*h[b]
                if test_band==b:
                    g=curve(shape,test_time,b)
                    z[6]=x*g
                    z[7]=g*g/hh+(.09*peak[b])**2
                z[8]+=extra
    return bank_out,chi
@njit(cache=True)
def summary_grid(grid):
    out=np.empty((len(grid),11))
    for k in range(len(grid)):
        age,r,lag,tr,tg,p,amp,c=grid[k]
        peak=r-age
        g0=curve(grid[k],peak,0)
        g15=curve(grid[k],peak+15,0)
        r15=curve(grid[k],peak+15,1)
        g30=curve(grid[k],peak+30,0)
        r30=curve(grid[k],peak+30,1)
        out[k,0]=age;out[k,1]=r;out[k,2]=peak
        out[k,3]=-2.5*math.log10(r15)
        out[k,4]=-2.5*math.log10(r30)
        out[k,5]=-2.5*math.log10(g15/g0)
        out[k,6]=max(3.,r+lag)-r
        out[k,7]=amp
        out[k,8]=-2.5*math.log10(g0)
        out[k,9]=-2.5*math.log10(g15/r15/g0)
        out[k,10]=-2.5*math.log10(g30/r30/g0)
    return out
LABELS='age rise phase dm15r dm30r dm15g lag shoulder color dcolor15 dcolor30 mg mr'.split()
def summarize(d,limits,ebv,grid,features,held=(0.,-1)):
    out,chi=fit(d,limits,grid,*held)
    good=d[d[:,2]>=3*d[:,3]]
    counts=np.bincount(good[:,1].astype(int),minlength=2)
    enough=counts>=2
    valid=np.array([True,True,True,enough[1],enough[1],enough[0],all(enough),enough[1],min(counts)>0,all(enough),all(enough),counts[0]>0,counts[1]>0])
    # Do not interpret the shape of a band without the necessary support.
    result=[]
    for k,z in enumerate(out):
        w=np.exp(.5*(z[:,0]-z[:,0].max()))
        w/=w.sum()
        mag=27.5-2.5*np.log10(z[:,1:3].clip(1.e-5))-ebv*np.array([3.30,2.29])
        value=np.column_stack([features,mag])
        value[:,8]+=mag[:,0]-mag[:,1]
        mid=w@value
        var=w@((value-mid)**2)
        magvar=w@np.minimum((2.5/np.log(10))**2*z[:,3:5]/z[:,1:3].clip(1.e-5)**2,9)
        var[11:]+=magvar;var[8]+=magvar.sum()
        mid[~valid]=np.nan;var[~valid]=np.nan
        s=np.sqrt(var)
        p=w@z[:,6];e=np.sqrt(w@((z[:,6]-p)**2+z[:,7]))
        # Diagnostics and conditional profile-weight ranges. Never treat these as calibrated uncertainties.
        order=np.argsort(grid[:,0])
        lo,hi=np.interp([.05,.95],np.cumsum(w[order]),grid[order,0])
        result.append((np.r_[mid,s,1/(w@w),max(0.,chi-w@z[:,5])/max(1,len(d)-2),lo,hi,w@z[:,8]],p,e))
        if not len(limits):
            result.append(result[0]);break
    return result
FIELDS=LABELS+['u_'+k for k in LABELS]+['ess','discrepancy','age05','age95','censor_cost']

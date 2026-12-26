"""A restricted forward model, not a physical-parameter estimator."""
from grid_n import *
from scipy.integrate import cumulative_trapezoid
GRID=np.arange(0.,91.,1.)
MS=1.98847e33
def power(t):
    # Ni and Co thermalized power per gram of nickel at peak, no inference about the late tail.
    return 3.22e10*np.exp(-t/8.8)+6.8e9*np.exp(-t/111.3)
def generate(seed=186):
    obs=curves();blocks=[];params=[];diag=[];cos=FlatLambdaCDM(H0=70.,Om0=.3)
    for j,(fam,ns) in enumerate(LIB.items()):
        n=[4096,4096,1536,1536,1024][j]
        u=qmc.Sobol(10,scramble=True,seed=seed+53*j).random_base2(14).T
        z=.006+.174*u[0];av=-.35*np.log(1-.98*u[1]);kind=(u[2]*len(ns)).astype(int)
        mass=np.zeros(len(z));vel=mass.copy();ni=mass.copy();tau=mass.copy();temp=mass.copy()
        if fam=='II':
            # H-rich plateau and interaction references are not powered solely by radioactive decay.
            stretch=.80+.40*u[3];lum=10**(41.6+1.6*u[4]);pday=np.full_like(z,np.nan);allowed=np.ones(len(z),bool)
        else:
            lo,hi,v0,v1,n0,n1,k0,k1={'Ia':(.9,1.55,8500,13000,.18,.92,.10,.18),
                'Ib':(1.1,5.5,5500,12000,.035,.26,.055,.095),'Ic':(.9,5.5,6000,14500,.035,.32,.055,.095),
                'IcBL':(1.6,7.,13500,25000,.08,.6,.055,.095)}[fam]
            mass=lo*(hi/lo)**u[3];vel=v0+(v1-v0)*u[4];ni=n0*(n1/n0)**u[5];opacity=k0+(k1-k0)*u[6]
            tau=np.sqrt(2*opacity*MS*mass/(13.7*2.99792458e10*vel*1.e5))/86400.
            pday=1.20*tau;lum=power(pday)*MS*ni*(.85+.3*u[7])
            temp=(lum/(4*np.pi*5.670374e-5*(vel*1.e5*pday*86400)**2))**.25
            allowed=(ni/mass<(.78 if fam=='Ia' else .22))&(temp>=3900)&(temp<=18000)
            stretch=pday/({'Ia':17.,'Ib':19.,'Ic':16.,'IcBL':15.}[fam])
            allowed&=(stretch>=.68)&(stretch<=1.48)
        idx=np.flatnonzero(allowed)[:n];assert len(idx)==n
        q=np.zeros((len(GRID),3,n),'f');phi=np.zeros(n)
        for h0,name in enumerate(ns):
            phase,w,flux,neg,_=template(name);jj=np.flatnonzero(kind[idx]==h0);ii=idx[jj];v=z[ii]
            # Avoid very large unsupported gaps, with no extrapolation to later epochs.
            gap=np.flatnonzero(np.diff(phase)>12)
            if len(gap):
                end=gap[0]+1;phase=phase[:end];flux=flux[:end]
            assert phase[-1]>30,name
            first=np.full(len(jj),max(-18.,phase[0]+.05))
            if fam!='II':first=np.maximum(first,-pday[ii]/stretch[ii]+.8)
            pos=first+u[8,ii]*(12.-first);phi[jj]=pos
            t=pos[:,None]+GRID[None,:]/((1+v[:,None])*stretch[ii,None])
            # Normalize the template's 3000-9000 A integrated maximum to a fraction of L_peak.
            distance=cos.luminosity_distance(v).value*MPC
            scale=(.55+.25*u[9,ii])*lum[ii]/(4*np.pi*distance**2)/(3631.e-23*1.e-11)
            for start in range(0,len(jj),256):
                z0=slice(start,start+256);times=t[z0];c0=np.arange(len(times))[:,None]
                k=np.searchsorted(phase,times,side='right').clip(1,len(phase)-1)
                f=(times-phase[k-1])/(phase[k]-phase[k-1])
                for b,mat in enumerate(filters(w,obs,v[z0],av[ii[z0]])):
                    curve=mat@flux.T
                    pp=((1-f)*curve[c0,k-1]+f*curve[c0,k])*scale[z0,None]
                    pp[(times>phase[-1])|(times<phase[0])]=np.nan
                    q[:,b,jj[z0]]=pp.T
            diag.append(dict(seed=seed,family=fam,template=name,n=len(jj),min_phase=phase[0],max_phase=phase[-1],support30=np.isfinite(q[30,0,jj]).mean(),support90=np.isfinite(q[-1,0,jj]).mean()))
        assert not np.any(q<0) and np.isfinite(q[0]).all() and (q[0]>0).all()
        params.append(pd.DataFrame(dict(fam=fam,label=cls(fam),name=np.array(ns)[kind[idx]],phase=phi,z=z[idx],av=av[idx],stretch=stretch[idx],
                   mass=mass[idx],velocity=vel[idx],nickel=ni[idx],temperature=temp[idx],td=tau[idx],L=lum[idx])))
        blocks.append(q);print(seed,fam,n,round(np.median(27.5-2.5*np.log10(q[0,1])),2),flush=True)
    x=pd.concat(params,ignore_index=True);B0=np.concatenate(blocks,axis=2)
    assert np.bincount(x.label).tolist()==[4096]*3
    x.to_csv(D/f'parameters{seed}.csv',index=False);table(diag,'bank'+str(seed))
    np.savez_compressed(D/f'grid{seed}.npz',flux=B0,families=x.fam.to_numpy(str),labels=x.label.to_numpy(),names=x.name.to_numpy(str))
if __name__=='__main__':
    lock()
    for seed in (186,812):generate(seed)

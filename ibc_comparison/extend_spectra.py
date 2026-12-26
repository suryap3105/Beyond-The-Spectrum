"""Balmer-region sensitivity of redshifted time series and a secondary-maximum control."""
from extend_fetch import OUT,HERE
from precision_library import sources,cache
from surfaces import BANDS
import hashlib,gzip,json,io
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

def flatten(w,s,windows):
    # Preserve the evolving sideband continuum. Taper the boundary of each modified interval.
    a=s.copy()
    for lower,upper in windows:
        left=np.median(s[:,(w>lower-70)&(w<=lower)],axis=1)
        right=np.median(s[:,(w>=upper)&(w<upper+70)],axis=1)
        use=(w>lower)&(w<upper)
        f=(w[use]-lower)/(upper-lower)
        blend=np.minimum(1.,np.minimum(f,1-f)*9.)
        a[:,use]=s[:,use]*(1-blend)+blend*((1-f)*left[:,None]+f*right[:,None])
    return a

def build():
    import sncosmo
    from scipy.interpolate import interp1d
    from precision_templates import library
    bank,labels,names=library()
    digests=json.loads((HERE/'precision/references/manifest.json').read_text())
    z=np.arange(36)*.01
    w=np.arange(2500.,9801.,10.)
    phase=np.arange(-100,201.)
    weights=[]
    for b in BANDS[:2]:
        band=sncosmo.get_bandpass(b)
        r=np.interp(w*(1+z[:,None]),band.wave,band.trans,left=0,right=0)
        weights.append(r*w/np.sum(r/w,axis=1)[:,None])
    def integrate(s):
        return np.stack([s@r.T for r in weights],axis=2)
    ref=[]
    groups=[]
    events=[]
    for j,(name,label) in enumerate(zip(names,labels)):
        if label not in ['Ia','Ib','Ic','Ic-BL','IIb','II']:continue
        # Include a modest set of plateau controls covering multiple events.
        if label=='II' and groups.count('II')>=6:continue
        if label=='Ia':
            control=bank[j].copy()
            # Linear interpolation in magnitude removes the red-band shoulder.
            u=phase[(phase>10)&(phase<42)]
            ramp=(u-10)/32
            control[:,1,111:142]=np.exp((1-ramp)*np.log(np.maximum(control[:,1,110,None],1.e-6))
                                 +ramp*np.log(np.maximum(control[:,1,142,None],1.e-6)))
            ref.extend([bank[j],control])
            groups.extend(['Ia','no_shoulder'])
            events.extend([name,name])
            continue
        raw=gzip.decompress(cache(name).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==digests[name]
        a=np.loadtxt(io.BytesIO(raw))
        t,c=np.unique(a[:,0],return_counts=True)
        assert np.ptp(c)==0
        sed=np.maximum(0.,interp1d(a[:c[0],1],a[:,2].reshape(len(t),-1),axis=1,
                        bounds_error=False,fill_value=0.)(w))
        original=integrate(sed)
        # Matched ablation of the blended H-alpha and H-beta regions, including blueshifted absorption.
        smooth=integrate(flatten(w,sed,[(4560,4950),(6120,6700)]))
        arr=[]
        for cube in [original,smooth]:
            response=np.zeros_like(bank[j])
            for k in range(len(z)):
                x=t-t[original[:,k,1].argmax()]
                taper=np.clip(1+(phase-x.min())/5,0,1)**2*np.exp(-np.maximum(0,phase-x.max())/45)
                for i in range(2):
                    response[k,i]=np.interp(phase,x,cube[:,k,i])*taper
                response[k]/=response[k].max()
            arr.append(response)
        np.testing.assert_allclose(arr[0],bank[j],atol=1e-9)
        group='Ibc' if label in ['Ib','Ic','Ic-BL'] else str(label)
        ref.append(arr[0]);groups.append(group);events.append(name)
        if group in ['Ibc','IIb']:
            ref.append(arr[1]);groups.append(group+'_flat');events.append(name)
    flux=np.ascontiguousarray(ref)
    assert np.isfinite(flux).all()
    np.savez(OUT/'line_bank.npz',flux=flux,group=groups,event=events)
    print('Spectral bank',np.unique(groups,return_counts=True),flush=True)

@lru_cache(1)
def library():
    with np.load(OUT/'line_bank.npz') as data:
        return data['flux'],data['group']

@njit(cache=True)
def likelihood(bank,a,z,ref):
    # Fit non-negative amplitude analytically. Marginalize over phase, duration and dust.
    out=np.zeros((len(bank),4))
    zz=min(.35,z)*100
    k=min(34,int(zz))
    frac=zz-k
    yy=0.
    for t,b,y,w in a:yy+=w*y*y
    for m in range(len(bank)):
        best=1.e30
        total=0.
        mt=0.
        mt2=0.
        for stretch in (.8,1.,1.25):
            scale=1./((1.+z)*stretch)
            for dt in range(-27,28,3):
                gg,rr,gy,ry=0.,0.,0.,0.
                for t,b,y,w in a:
                    day=max(0.,min(299.99,100.+(t-ref-dt)*scale))
                    i=int(day)
                    x=day-i
                    j=int(b)
                    f=(1-frac)*((1-x)*bank[m,k,j,i]+x*bank[m,k,j,i+1])+frac*((1-x)*bank[m,k+1,j,i]+x*bank[m,k+1,j,i+1])
                    if j==0:
                        gg+=f*f*w
                        gy+=f*y*w
                    else:
                        rr+=f*f*w
                        ry+=f*y*w
                for colour in (1.12,1.,.84,.68,.51,.36):
                    loss=max(0.,yy-max(0.,colour*gy+ry)**2/(colour*colour*gg+rr+1.e-14))
                    loss=loss/np.sqrt(len(a))+(np.log(colour)/.45)**2+(np.log(stretch)/.28)**2+(dt/14.)**2
                    if loss<best:
                        weight=np.exp((loss-best)*.5)
                        total*=weight;mt*=weight;mt2*=weight
                        best=loss
                    weight=np.exp(.5*(best-loss))
                    total+=weight
                    mt+=weight*dt
                    mt2+=weight*dt*dt
        out[m,0]=best-2*np.log(total/342.)
        out[m,1]=best
        out[m,2]=ref+mt/total
        out[m,3]=np.sqrt(max(0.,mt2/total-(mt/total)**2))
    return out

def prep(obs,ext,additional):
    v=obs.copy()
    v[:,0]-=v[0,0]
    v[:,2:]*=10**(.4*ext[v[:,1].astype(int),None])
    peak=v[:,2].max()
    red=v[v[:,1]==1]
    ref=red[red[:,2].argmax(),0] if len(red) else v[v[:,2].argmax(),0]
    a=v.copy()
    if len(additional):
        f=additional.copy()
        f[:,2:]*=10**(.4*ext[f[:,1].astype(int),None])
        # Limit the influence of difference-image artifacts and residual calibration error.
        f[:,2]=f[:,2].clip(-.4*peak,1.6*peak)
        f[:,3]=np.hypot(f[:,3],.055*peak)
        a=np.vstack([v,f])
    a[:,2:]/=peak
    a[:,3]=1./(a[:,3]**2+.069**2)
    return a,ref

def signals(obs,ext,z,additional):
    a,ref=prep(obs,ext,additional)
    flux,g=library()
    values=likelihood(flux,a,z,ref)
    out={}
    def avg(d):return -2*(logsumexp(-.5*d)-np.log(len(d)))
    for tag in ['Ia','Ibc','IIb','II','no_shoulder','IIb_flat','Ibc_flat']:
        ids=g==tag
        v=values[ids]
        out[tag]=avg(v[:,0])
        if tag in ('IIb','Ibc','Ia'):
            select=v[v[:,0].argmin()]
            out['epoch_'+tag]=select[2]
            out['date_sd_'+tag]=select[3]
            out['minimum_'+tag]=select[1]
    for tag in ['IIb','Ibc']:
        # Use the same templates and averaging weights for both hypotheses.
        out['line_'+tag]=out[tag+'_flat']-out[tag]
    out['line_contrast']=out['line_IIb']-out['line_Ibc']
    out['shoulder']=out['no_shoulder']-out['Ia']
    for tag in ['IIb','II','Ia']:out[tag+'_preference']=out['Ibc']-out[tag]
    return out

if __name__=='__main__':
    with threadpool_limits(limits=1):build()


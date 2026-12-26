"""Independent forward model and synthetic inverse checks for the physical branch."""
from physics import (np,tables,radio,salt_flux,dl,thermal,fit_lightcurve,MS,DAY,C,evaluate)
from surfaces import BANDS,HERE
import sncosmo as sn
from scipy.integrate import quad
from astropy.cosmology import FlatLambdaCDM
import json


def run():
    salt,bb,heat=tables()
    model=sn.Model(sn.get_source('salt2',version='T23'))
    rng=np.random.default_rng(72)
    diff=[]
    for b,band in enumerate(BANDS):
        for z in [.0113,.0367,.0881,.2022,.3448]:
            for x,c in [(-1.4,.055),(.7,-.086),(1.51,.224)]:
                t=np.sort(rng.uniform(-15,49,60))
                model.set(z=z,t0=0.,x0=.001,x1=x,c=c)
                ref=model.bandflux(band,t*(1+z),zp=23.90006562228223,zpsys='ab')
                pred=np.array([salt_flux(salt,b,z,s,x,c) for s in t])*.001
                diff.extend(abs(pred-ref)/max(ref))
    assert max(diff)<.01,max(diff)
    cosm=FlatLambdaCDM(H0=70,Om0=.3)
    z=np.linspace(.0001,.5,100)
    distance=np.max(abs(np.array([dl(t) for t in z])/cosm.luminosity_distance(z).to_value('cm')-1))
    assert distance<1e-5
    ar=[]
    for td in [4.88,11.32,19.67,41.3,73.12]:
        for t in [1.83,6.51,12.72,25.74,48.13,90.91]:
            val=quad(lambda s:2*s/td**2*np.exp((s*s-t*t)/td**2)*MS*(
                3.22e10*np.exp(-s/8.8)+6.8e9*np.exp(-s/111.3)),0,t,epsrel=1e-10)[0]
            ar.append(abs(radio(heat,t,td)/val-1))
    assert max(ar)<.01
    for k,x in enumerate([[14.,1.,.1],[-3.,*np.log([2.4,11000,.08])],
                          [-4.,*np.log([10.,1.,500.,.05,.45])],[-.8,*np.log([2.,11000,.06,6.,3.])]]):
        t=np.repeat(np.arange(0.,62.,1.8),2)
        a=np.column_stack([t,np.arange(len(t))%2,np.ones(len(t)),np.ones(len(t))])
        flux=np.empty(len(t))
        evaluate(k,np.asarray(x),.04,a,tables(),flux)
        a[:,2]=flux*300/max(flux) if k==0 else flux
        a[:,3]=max(a[:,2])*.02
        f=fit_lightcurve(a,'ZTF',[0.,0.],.04,23.90006562228223)
        print(k,[round(f[m+'_chi'],4) for m in ['salt','arn','plateau','cool']])
        assert f[['salt','arn','plateau','cool'][k]+'_chi']<.3
        if k==0:
            assert abs(f['salt_epoch']-14)<.8
        if k==1:
            assert abs(f['arn_td']/((.2*MS*2.4/(13.7*C*11000e5))**.5/DAY)-1)<.15
    r=dict(salt_points=len(diff),salt_max_peak_error=float(max(diff)),salt_median_peak_error=float(np.median(diff)),
           arnett_points=len(ar),arnett_max_relative_error=float(max(ar)),distance_max_relative_error=float(distance))
    print(r)
    (HERE/'pivot'/'numerics.json').write_text(json.dumps(r,indent=2))


if __name__=='__main__':
    run()

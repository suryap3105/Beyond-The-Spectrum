"""Label-independent light-curve reconstructions for dense training parents."""
from base_g import *
@njit(cache=True)
def shapes(g,t):
    a=np.empty((len(g),2,len(t)))
    for k in range(len(g)):
        for b in range(2):
            for i in range(len(t)):
                a[k,b,i]=curve(g[k],t[i]+g[k,1]-g[k,0],b)
    return a
def make():
    check();h,index=basic_info()
    grid=bank();times=np.arange(-60.,121.)
    b=shapes(grid,times);sq=b*b
    allcurves=joblib.load(R/'v102s/results/curves.joblib');lim=joblib.load(R/'v102s/results/limits.joblib')
    means=np.zeros((len(index),2,len(times)),np.float32);vari=np.zeros_like(means)
    for i,parent in enumerate(index):
        d=allcurves[parent].copy()
        assert abs(d[0,0]-h.trigger.iloc[parent])<1e-5
        d[:,0]-=d[0,0];assert d[-1,0]<=90+1e-6 and (lim[parent][:,0]<0).all()
        profile,_=fit(d,lim[parent],grid,0.,-1);p=profile[1]
        w=softmax(p[:,0]);amp=p[:,1:3]*10**(.4*h.MWEBV.iloc[parent]*np.array([3.30,2.29]))
        ampvar=p[:,3:5]*10**(.8*h.MWEBV.iloc[parent]*np.array([3.30,2.29]))
        scale=w@amp[:,1]
        assert scale>0
        for band in range(2):
            f=amp[:,band]/scale
            mean=(w*f)@b[:,band]
            second=(w*(f*f+ampvar[:,band]/scale**2))@sq[:,band]
            means[i,band]=mean;vari[i,band]=np.maximum(0,second-mean*mean)
        if (i+1)%700==0:print('Fitted reference curves',i+1,flush=True)
    assert np.isfinite(means).all() and np.isfinite(vari).all()
    assert np.allclose(means[:,1,60],1,atol=1e-4)
    np.savez_compressed(D/'profiles.npz',ids=h.index[index].to_numpy(str),parent=index,mean=means,var=vari,times=times)
    print('Profiles ready',len(index),np.quantile(means[:,0,60],[.05,.5,.95]))
if __name__=='__main__':make()

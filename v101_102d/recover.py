"""Alternate co-measurement arm. No unsupported forced-only parent can be admitted."""
from blocks import *
def main():
    x=target()
    obs=joblib.load(R/'observations.joblib')
    g=np.full((len(x),68),np.nan,'f4');p=np.full((len(x),4),np.nan,'f4')
    ok=np.zeros(len(x),bool)
    for i,(d,a,f,l,_,_) in enumerate(obs):
        v=np.vstack([d,a])
        v=v[np.argsort(v[:,0],kind='stable')]
        if not B.usable(v):continue
        ok[i]=True
        g[i]=B.summarize(v,x.MWEBV.values[i])
        p[i]=mag_peak(v)
        p[i,:2]-=x.MWEBV.values[i]*np.array([3.30,2.29])
    with np.load(R/'main.npz') as b:
        assert np.all(b['ok']<=ok) and np.array_equal(b['ids'],x.index)
        print('Additional detection-supported',pd.crosstab(x.cohort,ok&~b['ok']))
    np.savez_compressed(R/'merged.npz',ids=x.index.to_numpy(str),gr=g,peak=p,ok=ok)
if __name__=='__main__':main()

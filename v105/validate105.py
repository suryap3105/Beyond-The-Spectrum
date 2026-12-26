"""Check optimized scorer against the earlier audit, including ties and abstentions."""
from math105 import *
import policy104 as old
from score103 import stats
def verify_numeric():
    h,x,y,tr,te,f,side=layout()
    src=CACHE/"screen_000.npz"
    with np.load(src,allow_pickle=False) as a:
        bank,v,sizes=a["scores"],a["idx"],a["sizes"]
    met,par=evaluate_bank(bank,h,y,v,sizes,"test")
    checked=0
    nc,nt,_,nv=sizes
    idx=v[-nv:]
    q=h.Q_D.values
    for k in sorted(set(range(0,len(POL),31))|set(range(144))):
        fam,pop,route,arch,cal,src,rule,retain=POL[k]
        raw=bank[fam,pop,route]
        p,d=apply(bank[:,:,:,-nv:],k,par[k],q[idx])
        calv=v[:nc]
        use=h.original.values[calv] if src else np.ones(len(calv),bool)
        if not (arch==2 and cal==1):
            args=labels(k)
            params=old.calibrate(raw[:nc][use],y[calv][use],args[3],args[4])
            ref=old.forecast(raw[-nv:],args[3],args[4],params)
            assert np.allclose(ref[d>=0],p[d>=0],atol=2.e-5,rtol=0),args
        if not rule:
            eligible=h.original.values[v[nc:nc+nt]] if src else np.ones(nt,bool)
            cut=old.threshold(y[v[nc:nc+nt]][eligible],predict(raw[nc:nc+nt],arch,cal,par[k,:2])[eligible],labels(k)[3])
            assert np.isclose(cut,par[k,2],atol=1.e-10) and par[k,2]==par[k,3]
        for j,m in enumerate(masks(h,idx)):
            a=stats(y[idx][m],p[m],d[m])[0]
            for c,name in enumerate(METRICS[:17]):
                assert np.isclose(a[name],met[k,j,c],equal_nan=True,rtol=0,atol=1.e-10),(k,j,c,name,a[name],met[k,j,c])
            checked+=1
    print("Numeric comparisons",checked,"x 17 metrics. Temperature, ties and cutoff checks passed",flush=True)
if __name__=="__main__":verify_numeric()

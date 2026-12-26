"""Development-only exploratory rotation of all five field groups and five RA regions."""
import train_p as model
from metrics_p import *
from concurrent.futures import ThreadPoolExecutor
def main():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    model.init()
    h=model.h;y=model.y;q=model.q
    names=['gr','full','observer','pair','availability','no_limits']
    stats=[];params=[];uncertainty=[]
    for mode,block in [('fields',h.field.values[:MAIN].astype(int)%5),('sectors',np.floor(h.ra.values/72).astype(int))]:
        n=len(block);p={tag:np.full((n,4),np.nan) for tag in names}
        assert set(block)==set(range(5))
        def region(k):
            group=(block-k)%5
            tr=np.flatnonzero(group>=2)
            ca=np.flatnonzero((group==1)&h.calibration.values[:n]&(np.arange(n)<MAIN))
            th=np.flatnonzero((group==1)&~h.calibration.values[:n]&(np.arange(n)<MAIN))
            ix=np.flatnonzero(group==0);v=np.r_[ca,th,ix]
            splitcheck([tr,ca,th,ix])
            for name in names:
                clf=model.fit(name,tr,109031+k)
                raw=model.infer(name,clf,model.x[name][v])
                par=T.calibrate(raw,y[v],q[v],len(ca),len(th),0)
                p[name][ix]=score(raw[-len(ix):],par)
                if mode=='fields' and k==0:
                    with np.load(F/'rot31.npz') as b:
                        assert np.array_equal(b['ix'],ix) and np.allclose(p[name][ix],b[name],rtol=0,atol=1e-9)
                j=ix[~q[ix]]
                params.append(dict(split=mode,fold=k,key=name,train=len(tr),cal=len(ca),threshold=len(th),cutoff=par[2],**metric(y[j],p[name][j])))
        with ThreadPoolExecutor(2) as pool:list(pool.map(region,range(5)))
        for key,v in p.items():
            assert np.isfinite(v).all()
            for group,j in [('sparse',~q[:n]),('combined',np.ones(n,bool))]:
                stats.append(dict(split=mode,group=group,key=key,**metric(y[:n][j],v[j])))
        uncertainty+=draws(y[:n],p,~q[:n],mode,names,False)
        np.savez_compressed(R/(mode+'.npz'),ids=h.index[:n].to_numpy(str),block=block,**p)
    dump(pd.DataFrame(stats),'geography')
    dump(pd.DataFrame(uncertainty),'geography_paired')
    dump(pd.DataFrame(params).sort_values(['split','fold','key']),'geography_folds')
    print(pd.DataFrame(stats).query("group=='sparse'")[['split','key','Ibc','TP','FP','AP','loss']].round(4).to_string(index=False))
if __name__=='__main__':main()

"""Probe sensitivity of exploratory color measurements using development-only scores."""
from metrics_p import *
from color_p import more
from concurrent.futures import ThreadPoolExecutor
def run():
    C.verify(R/'forecast_seal.json');C.verify(R/'design_seal.json')
    h,_=cohort();q=h.quality.values;y=h.truth.map(B.codes).to_numpy(int)
    methods=['observer_dense','dense_measured','observer_measured']
    x=more();rows=[];spatial=[];timestamps=[]
    def fitone(tr,ca,th,ix,seed):
        splitcheck([tr,ca,th,ix])
        v=np.r_[ca,th,ix]
        w=1/np.sqrt(np.bincount(y[tr])[y[tr]]);w/=w.mean()
        out={}
        for key in methods:
            clf=T.fitmodel('lgb',x[key],y,tr,w,seed,False)
            raw=T.forecast(clf,x[key][v])
            par=T.calibrate(raw,y[v],q[v],len(ca),len(th),0)
            out[key]=score(raw[-len(ix):],par)
        return out
    def repeat(rep):
        with np.load(F/f'rot{rep:02}.npz') as b:
            tr,ca,th,ix=(b[k] for k in ['tr','ca','th','ix'])
            pred=fitone(tr,ca,th,ix,109000+rep)
            pred.update(gr=b['gr'],observer=b['observer'])
        for grp,mask in [('sparse',~q[ix]),('combined',np.ones(len(ix),bool))]:
            mets={k:metric(y[ix][mask],v[mask]) for k,v in pred.items()}
            for key,ref in [('dense_measured','gr'),('dense_measured','observer_dense'),('observer_measured','observer')]:
                rows.append(dict(rep=rep-5,key=key,reference=ref,group=grp,**{k:mets[key][k]-mets[ref][k] for k in ['AP','recall','FPR','loss','balanced','low']}))
    with ThreadPoolExecutor(2) as w:list(w.map(repeat,range(5,30)))
    dump(pd.DataFrame(rows).sort_values(['rep','group','key','reference']),'color_refits')
    for name in ['fields','sectors']:
        with np.load(R/(name+'.npz')) as a:
            block=a['block'];n=len(block)
            out={k:a[k] for k in ['gr','observer']}
        out.update({k:np.full((n,4),np.nan) for k in methods})
        for k in range(5):
            g=(block-k)%5
            tr=np.flatnonzero(g>=2);test=np.flatnonzero(g==0)
            va=(g==1)&(np.arange(n)<MAIN)
            ca=np.flatnonzero(va&h.calibration.values[:n]);th=np.flatnonzero(va&~h.calibration.values[:n])
            for key,v in fitone(tr,ca,th,test,109031+k).items():out[key][test]=v
        j=~q[:n]
        for key,v in out.items():
            assert np.isfinite(v).all()
            spatial.append(dict(split=name,key=key,**metric(y[:n][j],v[j])))
    with np.load(F/'rot30.npz') as a:
        tr,ca,th,ix=(a[k] for k in ['tr','ca','th','ix'])
        p=fitone(tr,ca,th,ix,109030)
        j=~q[ix]
        for key,v in dict(p,gr=a['gr'],observer=a['observer']).items():
            spatial.append(dict(split='temporal',key=key,**metric(y[ix][j],v[j])))
    dump(pd.DataFrame(spatial),'color_transfer')
    print(pd.DataFrame(spatial).query("key in ['gr','dense_measured']")[['split','key','Ibc','TP','FP','AP','loss']].round(4).to_string(index=False))
if __name__=='__main__':run()

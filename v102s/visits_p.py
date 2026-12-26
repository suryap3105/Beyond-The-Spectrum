"""Exploratory value of retaining an actual paired exposure. Selection on observed support limits causal interpretation."""
from common_p import *
from fit_p import bank,summary_grid,summarize
from color_p import measured
from metrics_p import draws
def nights(d):
    good=d[d[:,2]>=3*d[:,3]]
    stamp=np.floor(good[:,0]);obs=[]
    for night in np.unique(stamp):
        u=good[stamp==night]
        if len(set(u[:,1]))<2:continue
        mean=[np.average(x[:,0],weights=x[:,3]**-2) for x in [u[u[:,1]==i] for i in range(2)]]
        if abs(mean[0]-mean[1])<=.5:
            remove=1-int(d[0,1]) if night==np.floor(d[0,0]) else int(u[np.argmax(u[:,0]),1])
            obs.append((np.mean(mean),night,remove))
    return obs
def main():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    h,_=cohort();y=h.truth.map(B.codes).to_numpy(int);q=h.quality.values
    b=dict(np.load(R/'base.npz'))
    g=bank();s=summary_grid(g)
    curves=joblib.load(R/'curves.joblib');lim=joblib.load(R/'limits.joblib')
    kept=np.isfinite(np.load(R/'color_support.npz')['measured'][:,4])&~q
    ix=np.flatnonzero(kept)
    assert len(ix)==603 and sum(y[ix]==2)==28
    a=dict(np.load(R/'main.npz'))
    def vector(gr,f):return np.r_[gr,f[:11],f[13:28]].astype('f4')
    base=np.stack([vector(a['gr'][i],a['fit'][1,i]) for i in range(N)])
    order=['both_kept','hide_first','hide_repeat','hide_both']
    x=np.repeat(base[ix][None,:,:],4,axis=0)
    ok=np.ones((4,len(ix)),bool);log=[]
    for j,i in enumerate(ix):
        d=curves[i];ebv=b['dust'][i]
        o=nights(d)
        first=o[0];second=next(v for v in o if v[0]-first[0]>=5)
        item=dict(object_id=h.index[i],first=first[0]-d[0,0],repeat=second[0]-d[0,0],separation=second[0]-first[0])
        for k,drop in enumerate([[first],[second],[first,second]],start=1):
            keep=np.ones(len(d),bool)
            for t,date,band in drop:keep&=~((np.floor(d[:,0])==date)&(d[:,1]==band))
            assert keep[0]
            v=d[keep].copy()
            item[order[k]]=len(d)-len(v)
            ok[k,j]=B.usable(v)
            if not ok[k,j]:continue
            gr=B.summarize(v,ebv);v[:,0]-=v[0,0]
            f=summarize(v,lim[i],ebv,g,s)[1][0]
            x[k,j]=vector(gr,f)
        log.append(item)
    dump(pd.DataFrame(log),'paired_visits')
    p={key:np.full((len(ix),4),np.nan) for key in order}
    for k in range(5):
        tr,ca,th,te=roles(h,k)
        w=1/np.sqrt(np.bincount(y[tr])[y[tr]]);w/=w.mean()
        clf=T.fitmodel('lgb',base,y,tr,w,105061+k,False)
        j=np.flatnonzero(np.isin(ix,te))
        with np.load(R/'rotations'/f'rot{k:02}.npz') as r:par=r['params'][list(r['names']).index('observer')]
        for l,key in enumerate(order):
            p[key][j]=score(T.forecast(clf,x[l,j]),par,ok[l,j])
    assert np.allclose(p['both_kept'],np.load(R/'development.npz')['observer'][ix],rtol=0,atol=1.e-9)
    rows=[]
    group=np.ones(len(ix),bool)
    for name,sel in [('enrolled',group),('common',ok.all(0))]:
        for key,v in p.items():rows.append(dict(group=name,key=key,**metric(y[ix][sel],v[sel])))
    dump(pd.DataFrame(rows),'visit_metrics')
    dump(pd.DataFrame(draws(y[ix],p,ok.all(0),'common',order,False)),'visit_paired')
    np.savez_compressed(R/'visit_predictions.npz',ids=h.index[ix].to_numpy(str),**p)
    print(pd.DataFrame(rows)[['group','key','supported','Ibc','TP','FP','AP','loss','low']].round(4).to_string(index=False))
if __name__=='__main__':main()

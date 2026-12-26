"""Standalone V10.2F mechanism check. Matched training-only Ia controls and a single shrinkage correction."""
from base_f import *
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
def run():
    h,Y,sp,ref,x,s,pts=source()
    y=Y[sp];base=ref[sp];ids=h.index[sp];src=h.source.to_numpy()[sp];ok=s.usable.to_numpy()
    # Use only measurements offered to the classifier, including the limiting magnitude of already spent failed visits.
    events=joblib.load(C/'streams.joblib')
    nuisance=[]
    for j,oid in enumerate(ids):
        e=events[oid][0][np.fromstring(s.selected.iloc[j],sep=' ',dtype=int)]
        f=pts[j];det=f[:,2]/f[:,3];band=e[:,1]
        depth=np.where(np.isfinite(e[:,2]),27.5-2.5*np.log10(5*e[:,3]),e[:,3])
        nuisance.append([len(e),len(f),sum(band==0),sum(f[:,1]==0),np.log1p(max(det)),np.median(depth),
                         x[j,70],x[j,81],s.elapsed.iloc[j],x[j,120],x[j,94],x[j,102]])
    a=np.array(nuisance,dtype=float)
    value=x[:,98];sig=x[:,101]
    paired=ok&s['repeat'].to_numpy()&np.isfinite(value+sig)
    assert sum(paired&(y==2))==23
    # The only added quantity is measured colour change scaled by its propagated error and a 0.15 mag floor.
    signal=np.where(paired,(value/np.hypot(sig,.15)).clip(-3,3),0.)
    held=np.load(P/'cut_inputs.npz');pool=np.load(P/'pooled_oof.npz')
    results={key:base.copy() for key in ['unchanged','residual']};trace=[];pairs=[]
    for k in range(5):
        tr,ca,th,te=local_roles(h,sp,ok,k)
        use=tr[paired[tr]]
        va=np.ma.masked_invalid(a[use]);med=np.ma.median(va,axis=0).filled(0.);sd=np.maximum(va.std(0).filled(1.),1e-6)
        z=((np.where(np.isfinite(a),a,med)-med)/sd).clip(-4,4)
        pos=use[y[use]==2];neg=use[y[use]==0]
        # Each training Ibc receives one unique nearest Ia from the same source. Include existing color in matching.
        from scipy.optimize import linear_sum_assignment
        match=[]
        for survey in np.unique(src[pos]):
            i=pos[src[pos]==survey];j=neg[src[neg]==survey]
            if not len(j):continue
            d=cdist(z[i],z[j]);l,r=linear_sum_assignment(d)
            for pi,nj in zip(l,r):
                match.append((i[pi],j[nj]))
                pairs.append(dict(fold=k,Ibc=ids[i[pi]],Ia=ids[j[nj]],source=survey,distance=d[pi,nj],phase_gap=abs(a[i[pi],6]-a[j[nj],6]),
                                  visit_gap=abs(a[i[pi],0]-a[j[nj],0]),depth_gap=abs(a[i[pi],5]-a[j[nj],5])))
        assert set(sum(match,()))<=set(tr) and len(set(sum(match,())))==2*len(match)
        delta=np.array([signal[i]-signal[j] for i,j in match])
        def effect(d):
            if not len(d):return 0.
            return minimize_scalar(lambda b:np.logaddexp(0,-b*d).sum()+2*b*b,bounds=(-1.,1.),method='bounded').x
        b=effect(delta);jack=[effect(np.delete(delta,j)) for j in range(len(delta))]
        order=np.argsort(held['sid'+str(k)]);idx=np.r_[th,te];m=len(th)
        f=np.vstack([held['sparse'+str(k)][order],base[te,:3]])
        for name,w in results.items():
            p=f.copy()
            if name=='residual':
                rare=expit(np.log(f[:,2]/f[:,0])+b*signal[idx])
                p[:,2]=(1-f[:,1])*rare;p[:,0]=(1-f[:,1])*(1-rare)
                p[~paired[idx]]=f[~paired[idx]]
            c=cutoff(Y[np.r_[np.flatnonzero(sp)[th],held['id'+str(k)]]],np.r_[p[:m,2],held['dense'+str(k)][:,2]])
            w[te]=decide(p[m:],c)
            trace.append(dict(model=name,fold=k,matched=len(delta),beta=b if name=='residual' else 0.,min_delete_one=min(jack,default=np.nan),
                            max_delete_one=max(jack,default=np.nan),cut=c))
    np.testing.assert_allclose(results['unchanged'],pool['recut'][sp],equal_nan=True)
    rows=[]
    for name,v in results.items():
        for label,b in [('all',np.ones(len(y),bool)),('repeat',paired)]+[(str(src0),src==src0) for src0 in np.unique(src)]:
            m=b&ok;d=v[:,3];pred=v[m,2]
            rows.append(dict(group=label,model=name,Ibc=sum(b&(y==2)),TP=sum(b&(y==2)&(d==2)),FP=sum(b&(y!=2)&(d==2)),
                              AP=ap(y[m]==2,pred),low=low(y[m]==2,pred),loss=-(np.log(v[m,:3].clip(1e-12))[np.arange(m.sum()),y[m]]).mean()))
    save(trace,'repeat_fits');save(pairs,'matched_pairs')
    np.savez_compressed(P/'repeat.npz',ids=ids.to_numpy(str),**results)
    print(save(rows,'repeat_effects').round(5).to_string(index=False))
if __name__=='__main__':run()

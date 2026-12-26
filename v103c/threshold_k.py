"""Exploratory operating rules after the support check. No change to released probabilities or selection."""
from apply_k import *
from report_k import precision
def shift(p,g,y):
    # Regularized group residual. Prior mean is each group's average forecast, with 100 equivalent observations.
    d=np.zeros(4)
    for k in range(4):
        m=g==k
        if m.any():
            forecast=p[m].mean().clip(1.e-9,1-1.e-9)
            rate=((y[m]==2).sum()+100*forecast)/(m.sum()+100)
            d[k]=np.clip(logit(rate)-logit(forecast),-np.log(2),np.log(2))
    return d
def cutoffs(t,z,w):
    # Each row of w is a resampling of threshold parents, never of the outer test.
    ix=np.argsort(-z,kind='stable')
    end=np.flatnonzero(np.r_[np.diff(z[ix])!=0,True])
    h=(t[ix]==2);c=w[:,ix]
    tp=np.cumsum(c*h,1)[:,end]
    fp=np.cumsum(c*~h,1)[:,end]
    r=tp/tp[:,[-1]];f=fp/fp[:,[-1]]
    valid=(tp>0)&(f<=.02)&(.083*r>=.70*(.083*r+.917*f))
    k=np.argmax(tp*valid,1)
    proposed=np.where(valid.any(1),z[ix[end[k]]],NO)
    assert proposed[0]==operating(t,z)['cut']
    med=np.median(proposed[1:])
    safe=valid[0]&(z[ix[end]]>=med)
    cautious=z[ix[end[np.argmax(tp[0]*safe)]]] if safe.any() else NO
    assert cautious>=proposed[0] and feasible(t,z>=cautious)
    return proposed[0],cautious,np.mean(proposed[1:]>1)
def weights(t,seed0):
    rng=np.random.default_rng(seed0)
    w=np.zeros((102,len(t)),int);w[0]=1
    for k in range(3):
        j=np.flatnonzero(t==k)
        draw=rng.choice(j,(101,len(j)))
        np.add.at(w,(np.arange(1,102)[:,None],draw),1)
    return w
def run():
    C.verify(R/'fixed_seal.json');K.init()
    tables=[];pc={};details=[];deltas=[]
    for rep in range(30):
        a=load(rep,'pool');ix=a['test']
        with np.load(F/f'fixed{rep:02}.npz') as b:original={k:v[:len(ix)] for k,v in zip(b['keys'],b['outputs'])}
        for more in [0,1]:
            ca=a['cal2' if more else 'cal'];th=a['cut2' if more else 'cut']
            w=weights(K.y[th],103611+rep+100*more)
            for name in MAIN_V:
                for mode in ['legacy','partial']:
                    x=a[name][np.searchsorted(a['pos'],np.r_[ca,th,ix])]
                    g=K.cell[np.r_[ca,th,ix]];b=K.binary[np.r_[ca,th,ix]];n=len(ca);t=len(th)
                    cf=calibrator(x[:n],K.y[ca],g[:n],b[:n],mode)
                    pv=transform(x,g,b,mode,cf)
                    delta=shift(pv[:n,2],g[:n],K.y[ca])
                    for offset in [0,1]:
                        z=expit(logit(pv[:,2].clip(1.e-12,1-1.e-12))+delta[g]) if offset else pv[:,2]
                        normal,safe,failure=cutoffs(K.y[th],z[n:n+t],w)
                        for consensus,cut in enumerate((normal,safe)):
                            key=tag(name,'pool',mode,more,0)+f'__{offset}{consensus}'
                            p=pv[-len(ix):]
                            out=np.column_stack([p,np.where(z[-len(ix):]>=cut,2,(p[:,1]>p[:,0]).astype(int))])
                            if not offset and not consensus:
                                base=out
                                if rep<5 or not more:np.testing.assert_allclose(out,original[tag(name,'pool',mode,more,0)],atol=1e-9,rtol=0)
                            j=~K.q[ix];y=K.y[ix][j];call=out[j,3]==2
                            if consensus:assert np.all(~call|(unrestricted==2))
                            else:unrestricted=out[j,3]
                            details.append(dict(rep=rep,key=key,closed=cut>1,cut=cut,failure=failure,
                              TP=sum(call&(y==2)),FP=sum(call&(y!=2)),switched=sum(call!=(base[j,3]==2)),
                              **{k:v*offset for k,v in zip(CELLS,delta)}))
                            if rep<5:pc.setdefault(key,np.full((N,4),np.nan))[ix]=out
                            else:deltas.append(dict(rep=rep-5,key=key,delta_TP=sum(call&(y==2))-sum((base[j,3]==2)&(y==2)),
                                             delta_FP=sum(call&(y!=2))-sum((base[j,3]==2)&(y!=2))))
        if rep%10==9:print('Follow-up',rep,flush=True)
    log=pd.DataFrame(details);refits=pd.DataFrame(deltas)
    for key,v in pc.items():
        assert np.isfinite(v).all()
        q=log[(log.key==key)&(log.rep<5)]
        u=refits[refits.key==key]
        for grp in ['combined','sparse','sparse_no_pair','short_paired','repeat_sparse']:
            j=K.group_masks()[grp];z=metric(K.y[j],v[j])
            tables.append(dict(group=grp,key=key,closed=q.closed.sum(),**z,**precision(z)))
            if grp=='sparse':
                assert z['TP']==q.TP.sum() and z['FP']==q.FP.sum() and len(u)==25
    out=pd.DataFrame(tables)
    dump(out,'threshold_followup');dump(log,'threshold_detail');dump(refits,'threshold_refits')
    np.savez_compressed(R/'threshold_followup.npz',**pc)
    s=out.query("group=='sparse'")
    print(s[s.key.str.startswith('gr_peak__pool__legacy')][['key','closed','TP','FP','gates']].to_string(index=False))
    print(s.nlargest(4,'TP')[['key','closed','TP','FP','gates']].to_string(index=False))
    print('Passed sparse',sum(s.passes))
if __name__=='__main__':run()

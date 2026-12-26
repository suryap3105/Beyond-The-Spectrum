"""Neighbor concentration, strongest-reference deletion and size-preserving nulls."""
from head_g import *
def run():
    check()
    h,Y,sp,ref=load();y=Y[sp];q=np.load(D/'queries.npz');keep=q['ok'];n=q['count'];p=ref[sp,:3]
    rows=[];variants={};test_points=[];rng=np.random.default_rng(1709);draws=200
    null=np.full((len(y),draws),np.nan)
    scores=lambda key:variants.setdefault(key,np.full_like(p,np.nan))
    for k in range(5):
        a=np.load(D/f'edges{k}.npz');tr=a['tr'];labs=Y[tr];prior=np.load(D/f'learn{k}.npz')['prior']
        te=local_roles(h,sp,keep,k)[3]
        assert np.array_equal(a['idx'][-len(te):],te)
        e=a['primary'][-len(te):].astype(float)
        z,eff=pool(e,labs,1.)
        scores('primary')[te]=blend(p[te],z,eff,prior,n[te])
        scores('graph_alone')[te]=graph_prob(z,prior)
        top=e[:,labs==2].argmax(1);ibc=tr[labs==2];q0=np.arange(len(te))
        for j,who in enumerate(te):
            test_points.append(dict(fold=k,id=h.index[sp][who],target=y[who],leading=h.index[ibc[top[j]]],
                effective=eff[j,2],weight=np.exp(e[j,labs==2][top[j]]-z[j,2])/len(ibc),
                max_pull=.5*min(1.,eff[j].min()/3)*min(1.,n[who]/4)))
        for key,rm in [('without_leading',top),('without_random',rng.integers(len(ibc),size=len(te)))]:
            b=e[:,labs==2].copy();b[q0,rm]=-np.inf
            norm=logsumexp(b,axis=1);sc=z.copy();ne=eff.copy()
            sc[:,2]=norm-np.log(len(ibc)-1);ne[:,2]=np.exp(2*norm-logsumexp(2*b,axis=1))
            scores(key)[te]=blend(p[te],sc,ne,prior,n[te])
        # Stabilize exponentiation per query. Recompute both compatibility and effective count after shuffling.
        # Preserve training class totals within survey to keep source selection in the null.
        src=h.source.to_numpy()[tr];copies=np.tile(labs,(draws,1))
        for ix in np.unique(src):
            j=np.flatnonzero(src==ix)
            for row in copies:row[j]=rng.permutation(labs[j])
        kernel=np.exp(e-e.max(1,keepdims=True));stack=[];effective=[]
        for j in range(3):
            a0=(copies==j).T.astype(float);mass=kernel@a0
            stack.append(np.log(mass/sum(labs==j)));effective.append(mass**2/((kernel**2)@a0))
        zz=np.stack(stack,axis=-1);es=np.stack(effective,axis=-1)
        prob=graph_prob(zz,prior)
        split=prob[:,:,2]/(prob[:,:,1]+prob[:,:,2])
        gate=.5*np.minimum(1.,es.min(2)/3)*np.minimum(1.,n[te,None]/4)
        null[te]=p[te,2,None]+gate*((1-p[te,0,None])*split-p[te,2,None])
    truth=y[keep]==2
    tp=table(test_points,'leading_refs')
    for key,a in dict(frozen=p,**variants).items():
        v=a[keep];z0=variants['primary'][keep]
        rows.append(dict(method=key,AP=ap(truth,v[:,2]),low=low(truth,v[:,2]),mean_shift=np.mean(abs(v[:,2]-z0[:,2])),
          max_shift=max(abs(v[:,2]-z0[:,2])),shift_above_01=sum(abs(v[:,2]-z0[:,2])>.01)))
    scores0=np.array([ap(truth,b) for b in null[keep].T])
    assert np.isfinite(scores0).all()
    table(dict(AP=scores0),'shuffle')
    print(table(rows,'influence').round(5).to_string(index=False))
    print('Null AP',np.quantile(scores0,[.025,.5,.975]),'equal or higher',sum(scores0>=rows[1]['AP']))
    print('Effective count, maximum share and influence',tp[['effective','weight','max_pull']].median().to_dict())
    np.savez_compressed(D/'influence.npz',**variants)
if __name__=='__main__':run()

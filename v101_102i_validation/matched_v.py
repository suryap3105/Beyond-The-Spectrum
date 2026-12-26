"""Matched held-out forecast evaluation. Evaluate the same prior and after-measurement losses."""
from forecast_v import *
def check():
    lock();h,Y,sp,ref,s,curves,cost=parent_data()
    f,(mat,t,b,idx,cls,v)=panel(h,Y,sp,curves)
    bundle=np.load(D/'params.npz');ch=np.load(I/'channels.npz')
    f['class']=np.array(['Ia','II','Ibc'])[cls];f['source']=h.source.to_numpy()[idx]
    f['fold']=h.fold.to_numpy()[idx]
    f['previous_before']=-np.log2(f[['pIa','pII','pIbc']].to_numpy()[np.arange(len(idx)),cls])
    f['previous_after']=f.previous_before-f.old_actual
    for k in range(5):
        test=np.flatnonzero(h.fold.to_numpy()[idx]==k)
        assert set(idx[test])<=set(roles(h,k)[3])
        p,q=predict(mat[test],t[test],b[test],(bundle[f'p{k}'],bundle[f'q{k}']))
        alpha=float(bundle[f'alpha{k}'])
        pooled=(p[:,:,None]*q).sum(axis=1)
        adj=alpha*q+(1-alpha)*pooled[:,None,:]
        bits,score=scores(p,q,cls[test],v[test],bundle[f'rate{k}'][f.cell.to_numpy()[test]],alpha)
        # Recompute realized changes from posterior classification probabilities.
        post=p.copy()
        for i,j in enumerate(test):
            if v[j]>=0:post[i]*=adj[i,:,v[j]]/pooled[i,v[j]]
        assert np.allclose(post.sum(axis=1),1.)
        loss=lambda x:-np.log2(x[np.arange(len(test)),cls[test]])
        np.testing.assert_allclose(loss(p)-loss(post),score,atol=1e-9)
        f.loc[test,'current_before']=loss(p);f.loc[test,'current_after']=loss(post)
        f.loc[test,'current_actual']=score;f.loc[test,'current_expected']=bits
    rows=[]
    def one(tag,key,r):
        c=r.groupby('oid')[['previous_before','previous_after','current_before','current_after','old_actual','current_actual','current_expected']].mean()
        lo,hi=interval(c.current_actual.to_numpy())
        rows.append(dict(group=tag,level=key,parents=len(c),offers=len(r),**c.mean().to_dict(),lo=lo,hi=hi))
    one('all','all',f)
    for k in ['reason','class','source','fold']:
        for val,g in f.groupby(k):one(k,val,g)
    a=table(rows,'matched');print(a[['group','level','parents','old_actual','current_actual','lo','hi']].round(4).to_string(index=False))
    assert np.isclose(a.iloc[0].current_actual,csv('logscore').set_index('key').at['calibrated','observed'])
if __name__=='__main__':check()

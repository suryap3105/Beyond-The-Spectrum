"""Freeze full precision scores, actual queues and bootstrap memberships before outcomes."""
from confirmation.clear import *
from scipy.stats import rankdata
YRS=[2024,2025,2026]
K=[10,25,50]
def capacities(yr):
    cfg=read(C/'CONFIG.json')
    return {v[0]:v[YRS.index(yr)] for v in [cfg['primary']]+cfg['secondary']}
def plan(q,names,draws,seed):
    rng=np.random.default_rng(seed)
    samples=[]
    selected={(n,k):[] for n in names for k in K}
    for yr in YRS:
        limits=capacities(yr)
        ids=np.flatnonzero(q.year==yr)
        assert len(ids)
        z=np.vstack([ids,rng.choice(ids,size=(draws,len(ids)),replace=True)]).astype('int32')
        samples.append(z)
        slots={(n,k):np.full((draws+1,limits[k]),-1,np.int32) for n in names for k in K}
        for i in range(0,len(z),128):
            b=slice(i,i+128)
            a=z[b]
            w={name:q[name].to_numpy()[a] for name in names if name!='H3'}
            valid=np.isfinite(w['P0'])&np.isfinite(w['SP'])
            r=[rankdata(np.where(valid,w[t],np.inf),axis=1) for t in ['P0','SP']]
            w['H3']=np.where(valid,(r[0]+r[1])/(2*np.maximum(valid.sum(axis=1,keepdims=True),1)),np.nan)
            if i==0:q.loc[ids,'H3']=w['H3'][0]
            for name,v in w.items():
                order=np.argsort(-v,axis=1,kind='stable')[:,:max(limits.values())+1]
                top=np.take_along_axis(v,order,axis=1)
                key=np.take_along_axis(a,order,axis=1)
                for k,m in limits.items():
                    floor=np.nan_to_num(top[:,m,None],nan=-np.inf) if top.shape[1]>m else -np.inf
                    slots[name,k][b,:min(m,len(ids))]=np.where(top[:,:m]>floor,key[:,:m],-1)
        for k,v in slots.items():selected[k].append(v)
    return np.hstack(samples),{k:np.hstack(v) for k,v in selected.items()}
def main():
    register()
    cfg=read(C/'CONFIG.json')
    verify(C/'prefix')
    a=pd.read_parquet(C/'prefix/eligible.parquet')
    q=a[['idx','parent','year','source','n','sparse','admit','combined']].copy()
    arms=['P0','SP','SPcuts','nested','published','combined','H3']
    hosts=(C/'scores_hosts/receipt.json').exists()
    paths=['P0','svi','nested']
    if hosts:
        paths+=['hosts']
        arms+=['H1','H2']
        h=pd.read_parquet(C/'hosts/features.parquet')
        assert h.parent.equals(a.parent)
        q['hosted']=h.associated
        q['host_status']=h.status
    for name in paths:
        folder=C/('scores_'+name)
        verify(folder)
        t=pd.read_parquet(folder/('probabilities.parquet' if name in ['svi','nested'] else 'raw.parquet'))
        assert a.idx.equals(t.idx)
        for n in t.columns:
            if n not in q.columns:q[n]=t[n]
    original=q.copy()
    for n in arms:
        if n!='H3':q.loc[~q.admit,n]=np.nan
    ids,z=plan(q,arms,cfg['bootstrap'],cfg['seed'])
    out=C/'lock';out.mkdir()
    original.to_parquet(out/'ungated.parquet',index=False)
    q.to_parquet(out/'scores.parquet',index=False)
    np.savez_compressed(out/'memberships.npz',sample=ids,**{n+'_'+str(k):v for (n,k),v in z.items()})
    ledger=[]
    for (n,k),v in z.items():
        take=v[0][v[0]>=0]
        assert q.admit[take].all() and q[n][take].notna().all() and len(np.unique(take))==len(take)
        ledger.extend(dict(arm=n,k=k,idx=i,year=q.year[i],score=q[n][i]) for i in take)
    write(out/'queues.csv',pd.DataFrame(ledger))
    seal(out,n=len(a),arms=arms,host_inputs=hosts,bootstrap=cfg['bootstrap'],seed=cfg['seed'],outcomes_opened=False)
    print('locked',len(a),arms,len(ledger))
if __name__=='__main__':main()

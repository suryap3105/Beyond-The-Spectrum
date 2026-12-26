"""Fixed prediction controls on real visit subsets. Counterfactual deletion cannot prove a scheduling effect."""
from features_a import *
COST=['same','color','same2','one_color2','repeat2']
BUDGET=['depth5','depth8']
def design(d):
    # An anchor night needs qualifying visits in both bands. Compare one existing companion
    # with one distinct discovery-band observation at a similar time, keeping the same anchor.
    start=d[0,0];t=d[:,0];night=np.floor(t);primary=d[:,1]==d[0,1];ok=d[:,2]>=3*d[:,3]
    pair=[]
    for u in np.unique(night):
        a=np.flatnonzero((night==u)&primary&ok);b=np.flatnonzero((night==u)&~primary&ok)
        if not len(a) or not len(b):continue
        # Use the actual inverse-variance-weighted time convention of the measured-color features.
        center=np.average(t[a],weights=d[a,3]**-2)
        q=b[np.argmin(abs(t[b]-center))]
        if abs(center-t[q])<=.5:pair.append((.5*(center+t[q]),q))
    use=np.flatnonzero(primary)
    info=dict(first=False,second=False,delay=np.nan,delay2=np.nan,gap=np.nan,gap2=np.nan,anchor1=-1,anchor2=-1,other1=-1,other2=-1,same1=-1,same2=-1)
    variants={}
    for c,cut in [('depth5',5.),('depth8',5*10**.2)]:
        variants[c]=np.flatnonzero((np.arange(len(d))==0)|(d[:,2]>=cut*d[:,3]))
    def choices(at,q,avoid):
        v=np.flatnonzero(primary&ok&(np.arange(len(d))!=0)&~np.isin(night,avoid)&(abs(t-at)<=7))
        return v[np.argsort(abs(t[v]-at),kind='stable')]
    # Prefer an available repeated comparison with the earliest feasible pair, with no access to labels or scores.
    for stages in (2,1):
        for p,i in pair:
            if p-start>30:continue
            seconds=[(r,j) for r,j in pair if r-p>=5] if stages==2 else [(None,None)]
            for r,j in seconds:
                avoid=[night[i]]+([night[j]] if j is not None else [])
                for u in choices(p,i,avoid):
                    for v in (choices(r,j,avoid+[night[u]]) if stages==2 else [None]):
                        donor=[u]+([v] if v is not None else [])
                        a=use[~np.isin(use,donor)]
                        if not B.usable(d[a]):continue
                        def arm(*vis):return np.sort(np.r_[a,list(vis)]).astype(int)
                        variants.update(same=arm(u),color=arm(i))
                        info.update(first=True,delay=p-start,gap=abs(t[u]-p),anchor1=night[i],other1=i,same1=u)
                        if stages==2:
                            variants.update(same2=arm(u,v),one_color2=arm(i,v),repeat2=arm(i,j))
                            info.update(second=True,delay2=r-start,gap2=abs(t[v]-r),anchor2=night[j],other2=j,same2=v)
                        assert all(len(variants[k])==len(variants['same'])+(k.endswith('2')) for k in COST if k in variants)
                        assert all(0 in z and len(set(z))==len(z) for z in variants.values())
                        return variants,info
    return variants,info
def run():
    check('transfer')
    lock('visits',[P/'cadence_a.py',R/'transfer_seal.json'])
    h=old_data();dset=joblib.load(R/'original.joblib');l=joblib.load(U.U/'limits.joblib')[:N]
    base=U.read(R/'features.npz');j0=np.flatnonzero(~h.quality.to_numpy());sp=h.iloc[j0]
    n=len(sp);records=[];inputs={};support={};vis={}
    for name in COST+BUDGET:
        inputs[name]=(np.full_like(base['x'][0,j0],np.nan),np.full_like(base['z'][0,j0],np.nan))
        support[name]=np.zeros(n,bool);vis[name]=[]
    for k,(oid,row) in enumerate(sp.iterrows()):
        i=j0[k];d=dset[oid]['full'];e=row.MWEBV
        variants,meta=design(d);records.append(dict(object_id=oid,**meta))
        memo={tuple(range(len(d))):(base['x'][2,i],base['z'][2,i])}
        for label in COST+BUDGET:
            idx=variants.get(label,np.array([],int))
            vis[label].append(' '.join(map(str,idx)))
            if not len(idx) or not B.usable(d[idx]):continue
            if tuple(idx) not in memo:memo[tuple(idx)]=vec(d[idx],l[i],e)
            x,z=memo[tuple(idx)]
            inputs[label][0][k]=x;inputs[label][1][k]=z;support[label][k]=True
        if k%400==399:print('Measured',k+1,flush=True)
    ledger=pd.DataFrame(records)
    for label in vis:ledger['indices_'+label]=vis[label]
    ledger.to_csv(R/'visit_design.csv',index=False)
    for label in COST:
        assert np.array_equal(support[label],ledger['second' if label.endswith('2') else 'first'].values)
    data={};rot=sp.fold.to_numpy()
    for label,(x,z) in inputs.items():
        data['x_'+label]=x;data['z_'+label]=z;data['ok_'+label]=support[label]
    U.write(R/'visit_inputs.npz',ids=sp.index.to_numpy(str),**data)
    pred={}
    for k in range(5):
        # Score each retained parent with the original held-out model at the original cutoff.
        loc={name:np.flatnonzero((rot==k)&support[name]) for name in inputs}
        X0,Z0=[np.vstack([inputs[a][b][i] for a,i in loc.items()]) for b in (0,1)]
        ys=frozen(k,X0,Z0)
        start=0
        for label,idx in loc.items():
            for key,values in ys.items():
                v=pred.setdefault(key+'__'+label,np.full((n,4),np.nan));v[:,3]=np.where(np.isfinite(v[:,3]),v[:,3],-1.)
                v[idx]=values[start:start+len(idx)]
            start+=len(idx)
    U.write(R/'visit_calls.npz',ids=sp.index.to_numpy(str),**pred)
    lock('cadence',[R/'visits_seal.json',R/'visit_design.csv',R/'visit_inputs.npz',R/'visit_calls.npz'])
    y=sp.truth.map(B.codes).to_numpy(int);rows=[];res=[]
    for key,v in pred.items():
        policy,label=key.split('__')
        assert np.array_equal(v[:,3]>=0,support[label])
        j=np.ones(n,bool) if label in BUDGET else support[label]
        rows.append(dict(key=policy,view=label,**U.metric(y[j],v[j])))
    for key in POL:
        for old,new in [('same','color'),('same2','one_color2'),('one_color2','repeat2'),('same2','repeat2'),('depth8','depth5')]:
            a,b=pred[key+'__'+old],pred[key+'__'+new]
            j=(a[:,3]>=0)&(b[:,3]>=0)
            t=y[j];p={old:a[j],new:b[j]}
            detail=U.H.draws(t,p,np.ones(len(t),bool),'matched',[old,new],False)
            for z in detail:
                res.append(dict(policy=key,n=sum(j),Ibc=sum(t==2),**z))
    outputs(rows,'visit_metrics');outputs(res,'visit_differences')
    print(pd.DataFrame(rows)[['key','view','enrolled','Ibc','supported','TP','FP','AP','balanced']].round(4).to_string(index=False))
if __name__=='__main__':run()

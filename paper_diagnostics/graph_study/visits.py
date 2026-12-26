"""One labelled graph per transient. Exact topology collisions, then mean-SAGE and sum-GIN controls."""
from neighbors import *
def make(h,s):
    arr=joblib.load(C/'streams.joblib')
    dags=[];sig=[]
    for i,oid in enumerate(h.index):
        e=arr[oid][0][np.fromstring(s.selected.iloc[i],sep=' ',dtype=int)]
        # Finite fluxes only. Do not mistake a censored limiting magnitude for a flux/error pair.
        f=e[np.isfinite(e[:,2])];n=len(f);assert 2<=n<=7 and n==s.measured.iloc[i]
        t,b,v,u=f[:,:4].T;b=b.astype(int)
        assert np.all(np.diff(t)>=0) and set(b)<=set([0,1]) and (u>0).all()
        a=np.zeros((n,n));c=a.copy();d=a.copy()
        for j in range(n):
            if j:a[j,j-1]=1
            prior=np.flatnonzero(b[:j]==b[j])
            if len(prior):d[j,prior[-1]]=1
            pairs=(b!=b[j])&(np.floor(t)==np.floor(t[j]))&(abs(t-t[j])<=.5)&(v>=3*u)&(v[j]>=3*u[j])
            c[j,pairs]=1
        fac=10**(.4*h.MWEBV.iloc[i]*np.array([3.3,2.29])[b])
        v=v*fac;u=u*fac;scale=max(v.max(),1e-6)
        x=np.c_[b,1-b,np.log1p(t-t[0]),np.log1p(np.diff(t,prepend=t[0])),v/scale,u/scale,
            np.arcsinh(v/u),np.arcsinh(v/1000),np.log(u),np.log(scale)*np.ones(n),np.ones(n)]
        assert np.isfinite(x).all() and np.array_equal(c,c.T)
        dags.append((x,a,d,c))
        # The directed, typed chronology is a spanning path. Its only order-preserving bijection
        # takes node j to node j. Thus these discrete signatures exactly characterize isomorphism.
        sig.append(dict(n=n,band=''.join('gr'[j] for j in b),links=','.join('%d-%d'%(l,r) for l,r in zip(*np.where(np.triu(c)))) or '-'))
    return dags,pd.DataFrame(sig)
def block(g,mode):
    x,a,d,c=g
    def mean(e):return (e@x)/np.maximum(1,e.sum(1,keepdims=True))
    all_edges=np.maximum.reduce([a,d,c])
    if mode=='set':return x
    if mode=='time':return np.c_[x,mean(a)]
    if mode=='mean':return np.c_[x,mean(all_edges)]
    if mode=='typed':return np.c_[x,mean(a),mean(d),mean(c)]
    if mode=='sum':return 1.25*x+all_edges@x
    if mode=='no_edges_sum':return 1.25*x
    if mode=='rewired':
        # Preserve all labelled edges and degrees up to isomorphism but scramble their alignment with measured flux.
        p=np.random.default_rng(404+len(x)).permutation(len(x))
        return np.c_[x,mean(a[p][:,p]),mean(d[p][:,p]),mean(c[p][:,p])]
    raise ValueError(mode)
def graph_net(z,inc,y,tr,seed,gin):
    rng=np.random.default_rng(seed)
    n=24;T=np.eye(3)[y[tr]]
    W=rng.normal(scale=.16,size=(z.shape[1],n));b=np.zeros(n)
    U=rng.normal(scale=.18,size=(n,n));c=np.zeros(n);V=rng.normal(scale=.12,size=(n,3));d=np.log(T.mean(0))
    # Limit message passing and training to whole training graphs. No graph touches any other object.
    H=inc[tr];used=np.unique(H.indices);H=H[:,used];x=z[used]
    param=[W,b,U,c,V,d];state=[(np.zeros_like(p),np.zeros_like(p)) for p in param]
    def forward(x,H):
        f=np.maximum(0,x@W+b);pool=f if gin else H@f
        second=np.maximum(0,pool@U+c)
        r=(H@second) if gin else second
        return f,pool,second,r,softmax(r@V+d,axis=1)
    for i in range(1,51):
        f,pool,second,r,p=forward(x,H)
        dv=(p-T)/len(tr);dr=dv@V.T
        ds=(H.T@dr if gin else dr)*(second>0);dp=ds@U.T
        df=(dp if gin else H.T@dp)*(f>0)
        grad=[x.T@df+.002*W,df.sum(0),pool.T@ds+.002*U,ds.sum(0),r.T@dv+.002*V,dv.sum(0)]
        adam(param,grad,state,i)
    return forward(z,inc)[-1]
def run():
    h,y,x,q,s=data();dags,sig=make(h,s);R=Record(h,y)
    sig['truth']=[cls[t] for t in y];sig['fold']=h.fold.to_numpy()
    keys=['band','links']
    sig['classes']=sig.groupby(keys).truth.transform('nunique')
    sig['multiplicity']=sig.groupby(keys).truth.transform('size')
    table(sig,'topologies')
    print('exact labelled signatures',sig.groupby(keys).ngroups,'mixed events',sum(sig.classes>1),'mixed Ibc',sum((sig.classes>1)&(y==2)),flush=True)
    owner=np.repeat(np.arange(len(h)),sig.n)
    for k,tr,ca,th,te in rotations(h):
        # Exact structural lookup with prior shrinkage. All counts come from training only.
        pri=np.bincount(y[tr])/len(tr);sigs=list(zip(sig.band,sig.links))
        lookup={}
        for i in tr:lookup.setdefault(sigs[i],10*pri.copy())[y[i]]+=1
        val=np.stack([lookup.get(t,pri) for t in sigs]);R.add('topology',val/val.sum(1,keepdims=True),th,te)
        nodes=np.vstack([g[0] for g in dags])
        z=transform(nodes,np.flatnonzero(np.isin(owner,tr)));z[:,-1]=1
        verts=[(z0,*g[1:]) for z0,g in zip(np.split(z,sig.n.cumsum().to_numpy()[:-1]),dags)]
        for mode in ['set','time','mean','typed','rewired','no_edges_sum','sum']:
            gin=mode in ('sum','no_edges_sum')
            counts=np.ones(len(owner)) if gin else 1./sig.n.to_numpy()[owner]
            H=csr_matrix((counts,(owner,np.arange(len(owner)))),shape=(len(h),len(owner)))
            data_x=np.vstack([block(g,mode) for g in verts])
            if k==0 and mode!='rewired':
                for i in range(35):
                    v,a,d,c=verts[i];r=np.random.default_rng(111+i).permutation(len(v))
                    other=(v[r],a[r][:,r],d[r][:,r],c[r][:,r])
                    np.testing.assert_allclose(block(other,mode),block(verts[i],mode)[r],atol=1.e-8)
            p=np.mean([graph_net(data_x,H,y,tr,718+17*k+j,gin) for j in range(3)],axis=0)
            R.add(mode,p,th,te);R.add(mode+'_temp',cal(p,y,ca),th,te)
        print('visit fold',k,flush=True)
    R.save('visits')
if __name__=='__main__':run()

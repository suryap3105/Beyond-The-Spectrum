"""Inductive object graphs. Each target, including training targets, can only read other training covariates."""
from common import *
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesClassifier
def transform(x,tr):
    a=x.astype(float)
    m=np.ma.median(np.ma.masked_invalid(a[tr]),axis=0).filled(0)
    im=np.where(np.isfinite(a),a,m)
    return StandardScaler().fit(im[tr]).transform(im).clip(-4,4)
def edges(z,tr,cols,degree=8,seed=None):
    if seed is None:d=cdist(z[:,cols],z[tr][:,cols],'sqeuclidean')
    else:d=np.random.default_rng(seed).random((len(z),len(tr)))
    d[tr,np.arange(len(tr))]=np.inf
    nn=tr[np.argpartition(d,degree-1,axis=1)[:,:degree]]
    assert not (nn==np.arange(len(z))[:,None]).any() and np.isin(nn,tr).all()
    mat=csr_matrix((np.full(nn.size,1./degree),(np.repeat(np.arange(len(z)),degree),nn.ravel())),shape=(len(z),len(z)))
    return mat,nn
def adam(par,grad,state,i,rate=.006):
    for k,(p,d) in enumerate(zip(par,grad)):
        a,b=state[k];a*=.9;a+=.1*d;b*=.999;b+=.001*d*d
        p-=rate*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-8)
def heads(a,y,tr,seed,shared=False):
    # One mean-SAGE layer [self,mean(neighbors)] W, ReLU, classification. Neighbor features are static.
    # In the independent variant each class has its own hidden weights and binary log loss.
    rng=np.random.default_rng(seed);T=np.eye(3)[y[tr]];prior=T.mean(0)
    x=a[tr];width=48 if shared else 16
    w=rng.normal(scale=.06,size=(x.shape[1],48));b=np.zeros(48)
    u=rng.normal(scale=.09,size=(48,3));c=np.log(prior) if shared else logit(prior)
    mask=np.ones_like(u) if shared else np.repeat(np.eye(3),width,axis=0)
    u*=mask
    param=[w,b,u,c];state=[(np.zeros_like(p),np.zeros_like(p)) for p in param]
    for i in range(1,46):
        h=np.maximum(x@w+b,0);v=h@u+c
        dz=((softmax(v,axis=1) if shared else expit(v))-T)/len(tr)
        dh=(dz@u.T)*(h>0)
        grad=[x.T@dh+.002*w,dh.sum(0),(h.T@dz+.002*u)*mask,dz.sum(0)]
        adam(param,grad,state,i)
    assert not np.any(u[mask==0])
    v=np.maximum(a@w+b,0)@u+c
    if shared:return softmax(v,axis=1)
    return expit(v)
def run():
    h,y,x,q,s=data();R=Record(h,y);audit=[]
    for k,tr,ca,th,te in rotations(h):
        a=transform(x,tr)
        shape=groups['band_shape']+groups['fit_shape']
        # A second relation uses colour values with no quality or availability-only coordinates.
        col=[76,77,78,94,95,96,98,99,102,103,104,105,106]
        relations={'all':np.arange(121),'shape':shape,'color':col,'random':None}
        agg={}
        for key,cols in relations.items():
            mat,nn=edges(a,tr,cols,seed=1000+k if cols is None else None)
            agg[key]=mat@a
            assert np.allclose(agg[key][te],a[nn[te]].mean(1))
            for j,c in enumerate(cls):
                ix=te[y[te]==j]
                audit.append(dict(fold=k,relation=key,truth=c,n=len(ix),same=sum((y[nn[ix]]==j).sum(1)),total=nn[ix].size,train_prior=np.mean(y[tr]==j),same_source=np.mean(h.source.to_numpy()[nn[ix]]==h.source.to_numpy()[ix,None])))
        blank=np.zeros_like(a)
        variants={'self':(blank,blank),'random':(agg['random'],blank),'all':(agg['all'],blank),
            'color':(agg['color'],blank),'shape':(agg['shape'],blank),'dual':(agg['color'],agg['shape'])}
        for tag,(a1,a2) in variants.items():
            for shared in ([False,True] if tag in ['all','self'] else [False]):
                key=tag+('_joint' if shared else '_independent')
                z=np.c_[a,a1,a2]
                raw=np.stack([heads(z,y,tr,912+13*k+r,shared) for r in range(3)]).mean(0)
                if not shared:
                    for j,c in enumerate(cls):
                        audit.append(dict(fold=k,relation='head_'+tag,truth=c,n=len(te),binary_AP=ap(y[te]==j,raw[te,j])))
                p=raw/raw.sum(1,keepdims=True)
                R.add(key,p,th,te)
                R.add(key+'_temp',cal(p,y,ca),th,te)
            if tag in ['all','dual','random']:
                z=np.c_[a,a1] if tag!='dual' else np.c_[a,a1,a2]
                et=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+k,n_jobs=1)
                p=et.fit(z[tr],y[tr]).predict_proba(z);R.add('ET_plus_'+tag,p,th,te)
        print('fold',k,flush=True)
    R.save('neighbors');table(audit,'edge_audit')
if __name__=='__main__':run()

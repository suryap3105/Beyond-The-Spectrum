"""Inductive heads on the class evidence and independent physical inputs, plus fixed non-neural controls."""
from edges_g import *
import graph_f as GF
def graph_prob(z,prior):
    # Profile evidence has no calibrated probability interpretation, hence a bounded log contrast.
    return softmax((z-z.max(-1,keepdims=True)).clip(-6,0)+np.log(prior),axis=-1)
def update(f,p,w,keep=True):
    if keep:
        a=p[...,2]/(p[...,1]+p[...,2]).clip(1.e-15)
        p=np.stack([f[...,0],(1-f[...,0])*(1-a),(1-f[...,0])*a],axis=-1)
    return f+w[...,None]*(p-f)
def blend(f,z,eff,prior,n,keep=True):
    gate=.50*np.minimum(1,eff.min(-1)/3.)*np.minimum(1,n/4.)
    return update(f,graph_prob(z,prior),gate,keep)
def features(v,w,t):
    # Differenced log support for each pair, and effective fractions in each reference library.
    dif=np.column_stack([v[:,0]-v[:,1],v[:,2]-v[:,0],v[:,2]-v[:,1]])
    return np.c_[dif.clip(-6,6)/2,w/t]
def intensify(labels,edge):
    a,eff=pool(edge,labels,.2)
    return a,eff
def build():
    check()
    h,y,sp,ref,x,s,points=samples();q=np.load(D/'queries.npz')
    lib=profiles();z,u=GF.channels(x,points);ok=q['ok'];n=q['count']
    records=[]
    for k in range(5):
        tr,parts=get_roles(h,k);ts,ca,th,te=[a[ok[a]] for a in parts]
        idx=np.r_[ca,th,te]
        assert not set(tr)&set(np.flatnonzero(sp)[ts])
        m,v=references(lib,tr);a=np.load(D/f'edges{k}.npz')
        assert np.array_equal(a['idx'],idx) and np.array_equal(a['tr'],tr)
        # Training and inference use exactly the same dense library, drawn strictly from the fitting partition.
        edge=batch(q['d'][ts],n[ts],q['lim'][ts],q['nl'][ts],m,v,True)[:,:,0]
        train_labels=y[tr];prior=np.bincount(y[sp][ts])/len(ts)
        count=np.bincount(train_labels)
        inp,_=GF.inputs(z,u,x,ts,1,1,1,1,control='none',salt=k)
        hold=np.load(F/f'graph{k}.npz')
        out={}
        for label,temp in [('self',1.),('proto',1.),('broad',4.),('sharp',.2),('permute',1.)]:
            model=inp.copy()
            labels=train_labels if label!='permute' else np.random.default_rng(21700+k).permutation(train_labels)
            if label!='self':
                q1,q2=pool(edge,labels,temp)
                b1,b2=pool(a['primary'],labels,temp)
                if label=='proto':
                    np.testing.assert_allclose(a['scores'][:,63],b1)
                    np.testing.assert_allclose(a['ess'][:,63],b2)
                if label=='sharp':
                    out['sharp_z']=b1;out['sharp_eff']=b2
                add=np.zeros((len(x),6));add[ts]=features(q1,q2,count);add[idx]=features(b1,b2,count)
                model[:,:,30:36]=add[None]
            for w in [0,1]:
                p,_=GF.ensemble(model,y[sp],ts,w,k)
                out[label+str(w)+'raw']=p[idx]
                out[label+str(w)]=B.temperature(p,y[sp],ca)[0][idx]
                if label=='self':
                    np.testing.assert_allclose(out[label+str(w)],hold['self11'+str(w)+'1'],atol=1e-10)
        out['prior']=prior
        np.savez_compressed(D/f'learn{k}.npz',idx=idx,**out)
        for j in range(3):
            records.append(dict(fold=k,cl=B.cls[j],n_ref=count[j],n_sparse_train=int((y[sp][ts]==j).sum()),test=int((y[sp][te]==j).sum()),
                ess_sharp=np.median(out['sharp_eff'][-len(te):,j]),ess_selective=np.median(a['ess'][-len(te):,63,j]),
                ess_broad=np.median(a['ess'][-len(te):,62,j])))
        print('Independent heads',k,flush=True)
    print(table(records,'reference_support').round(2).to_string(index=False))
if __name__=='__main__':build()

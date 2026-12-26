"""Cross-fitted residual hierarchy, isolated calibration and held-out override tests."""
from learn_l import *
PRIMARY='11111'
def correction(orig,s,b,active):
    # Update the CC log odds and the conditional odds. Reconcile the implied Ibc/Ia
    # odds with the dedicated binary estimate only where that head supplied evidence.
    base=logits(orig)
    shift=s*(b*np.array(list(map(int,active[:3]))))
    u=base[:,0]+shift[:,0]
    v=base[:,1]+shift[:,1]
    use=shift[:,2]!=0
    # Difference of log conditional probabilities, relative to the original ratio.
    implied=shift[:,0]+np.logaddexp(0,-base[:,1])-np.logaddexp(0,-v)
    u[use]+=.5*(shift[use,2]-implied[use])
    new=pq(expit(u),expit(v))
    same=~np.any(shift,axis=1)
    new[same]=orig[same]
    return new
def coef(orig,s,t,cal):
    l=logits(orig[cal]);out=[]
    for j in range(3):
        inc,y=tasks(t[cal],j);z=l[inc,j];q=s[cal,j][inc];r=y[inc]
        def cost(a):
            return (np.logaddexp(0,z+a*q)-r*(z+a*q)).sum()+a*a
        b=minimize_scalar(cost,bounds=(0.,1.),method='bounded')
        out.append(float(b.x) if b.fun<cost(0.)-1e-8 else 0.)
    return np.array(out)
def aggregate(E,C,W,pr,we,omit=None):
    w=W[pr].copy()
    if omit is not None:w[:,omit]=0.
    w/=np.maximum(w.sum(1,keepdims=True),1.e-10)
    x=E[pr]*w
    if we:x=x*C[pr]
    return x.sum(-1)
def operating(y,prob,ids,cut,budget):
    w=decide(prob,cut);t=y==2
    loss=-np.log(prob[np.arange(len(y)),y].clip(1e-12))
    ece=sum(abs((t-prob[:,2])[np.minimum((prob[:,2]*10).astype(int),9)==b].sum()) for b in range(10))/len(t)
    return dict(AP=average_precision_score(t,prob[:,2]),hits=cap(y,prob[:,2],int(sum(~t)//50)),
                queue=sum(t[queue(prob[:,2],ids,budget)]),tp=sum(t&(w[:,3]==2)),fp=sum(~t&(w[:,3]==2)),
                ECE=ece,loss=loss.mean(),balanced=np.mean([loss[y==b].mean() for b in range(3)]))
def allow(a,b):
    return all(b[j]>a[j] for j in ('AP','hits','queue')) and b['tp']>=a['tp'] and b['fp']<=a['fp'] and all(b[j]-a[j]<=m for j,m in [('ECE',.01),('loss',.025),('balanced',.025)])
def sets(t,prob,th,test):
    S=np.zeros_like(prob,bool);info=[]
    for b in range(3):
        q=1-prob[th&(t==b),b];n=len(q);i=int(np.ceil(.9*(n+1)))
        margin=1. if i>n else np.sort(q)[i-1]
        S[test,b]=(1-prob[test,b])<=margin
        info.append(dict(label=b,n=n,rank=i,cut=margin))
    return S,info
def run():
    h,y,sp,ref,z,ix=setup();p=h[sp];m=len(p);t=y[sp];ids=p.index.to_numpy(str)
    prior=np.load(K/'pred.npz')
    dense=np.load(R/'v104f_graph/cut_inputs.npz')
    assert np.array_equal(ids,prior['ids'])
    forecasts={};regions={};diagnostic=[];decisions=[];betas=[];quality=[];cuts=[];scores=[]
    for k in range(5):
        tr,cal,th,te=roles(h,k);key=str(k)
        ca,a,test=[p.index.isin(h.index[u]) for u in [cal,th,te]]
        assert np.array_equal(test,p.fold.to_numpy()==k)
        valid=ix['H']>=0;ca&=valid;a&=valid
        oldcut=float(z['cut'+key]);testok=test&valid
        assert not (ca&a|ca&test|a&test).any()
        dense_ix=dense['id'+key];assert set(dense_ix)==set(th[~sp[th]])
        for seed in (407,913):
            f=np.load(D/f'e{seed}_{k}.npz');arms=f['arms'].tolist()
            assert np.array_equal(f['training'],h.index[tr]) and np.array_equal(ids,f['ids'])
            E=f['evidence'];C=f['confidence'];W=f['alpha'];valids=np.concatenate([ix[o]>=0 for o in arms])
            # Missing rows are placeholders. They are excluded from every fit, score and decision.
            orig=np.vstack([z['p'+key][np.maximum(0,ix[o])] for o in arms])
            orig[~valids]=1/3
            pred={'control':orig}
            specs=[(i,j,None) for i in range(2) for j in range(2)]+[(1,1,g) for g in range(len(channels))] if seed==407 else [(1,1,None)]
            for pr,we,omit in specs:
                tag=str(pr)+str(we) if omit is None else 'minus_'+list(channels)[omit]
                s=aggregate(E,C,W,pr,we,omit)
                b=coef(orig[:m],s[:m],t,ca)
                betas.append(dict(seed=seed,fold=k,tag=tag,n=sum(ca),Ibc=sum(t[ca]==2),**dict(zip(heads,b))))
                for comb in (itertools.product([0,1],repeat=3) if seed==407 and omit is None else [(1,1,1)]):
                    bits=''.join(map(str,comb))+str(pr)+str(we)
                    name='seed913' if seed!=407 else (tag if omit is not None else bits)
                    pred[name]=correction(orig,s,b,bits)
                if seed==407 and tag=='11':
                    for i in np.flatnonzero(testok):
                        scores.append(dict(oid=ids[i],fold=k,**dict(zip(heads,s[i]*b)),**{c:bool(np.any(C[1,i,:,g]*W[1,:,g])) for g,c in enumerate(channels)}))
            if seed==913:
                record(forecasts,'H__seed913',m,testok,decide(pred['seed913'][testok],oldcut))
                continue
            for name in ('flat','hier'):
                prob=f[name]
                _,r=F.temperature(prob[:m],t,np.flatnonzero(ca))
                pred[name]=softmax(np.log(prob.clip(1.e-10))*r,axis=1)
                quality.append(dict(fold=k,model=name,temperature_inverse=r))
            old=orig[:m];new=pred[PRIMARY][:m];budget=max(1,int(np.floor(sum(a)*21/m+.5)))
            s0,s1=[operating(t[a],v[a],ids[a],oldcut,budget) for v in (old,new)]
            use=allow(s0,s1)
            for name,r in zip(['control',PRIMARY],[s0,s1]):
                decisions.append(dict(fold=k,model=name,allow=use,cut=oldcut,n=sum(a),positives=sum(t[a]==2),budget=budget,**r))
            pred['guard']=pred[PRIMARY] if use else orig
            for name,prob in pred.items():
                for j,arm in enumerate(arms):
                    if j and name not in ('control',PRIMARY,'guard','flat','hier'):continue
                    w=prob[j*m:(j+1)*m];ok=test&(ix[arm]>=0)
                    record(forecasts,arm+'__'+name,m,ok,decide(w[ok],oldcut))
            for name,prob in [('control',old),(PRIMARY,new)]:
                S,info=sets(t,prob,a,testok)
                regions.setdefault(name,np.zeros((m,3),bool))[testok]=S[testok]
                diagnostic.extend(dict(model=name,fold=k,**u) for u in info)
                for pooled in (0,1):
                    Y=t[a];v=prob[a,2]
                    if pooled:
                        Y=np.r_[Y,y[dense_ix]];v=np.r_[v,dense['dense'+key][:,2]]
                    cut=F.cutoff(Y,v);tag='pooled' if pooled else 'sparse'
                    record(forecasts,'H__'+name+'_'+tag,m,testok,decide(prob[testok],cut))
                    cuts.append(dict(model=name,fold=k,mode=tag,n=len(Y),positives=sum(Y==2),frozen=oldcut,new=cut))
        print('fold',k,'override',use,'threshold positives',sum(t[a]==2),flush=True)
    for arm in ARMS:
        key=arm+'__control'
        np.testing.assert_allclose(forecasts[key],prior[key],atol=1.e-9,equal_nan=True)
        forecasts[arm+'__compact']=prior[arm+'__compact']
    for rows,k in [(diagnostic,'set_rules'),(decisions,'guard'),(betas,'coefficients'),(quality,'temperatures'),(cuts,'thresholds'),(scores,'shifts')]:table(rows,k)
    np.savez_compressed(D/'sets.npz',ids=ids,**regions)
    np.savez_compressed(D/'pred.npz',ids=ids,**forecasts)
if __name__=='__main__':run()

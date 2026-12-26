"""Cross-fitted replay using unchanged operating points and real test data."""
from augment_n import *
from base_h import parent_data
import timing_h as th
from train_k import build,matrices,SOFT
from measure_k import joint,recovery
from color_j import features
def run(secondary=False):
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];t=y[sp];ids=p.index.to_numpy(str);m=len(ids)
    table0=csv('fallback' if secondary else 'timing');groups={(a+'_'+b):v.set_index('oid').loc[ids] for (a,b),v in table0.groupby(['context','policy'])}
    hist=joblib.load(J/'views.joblib');views=[hist[o]['H'] for o in h.index];dust=h.MWEBV.to_numpy()
    X=np.stack([represent(q,e) for q,e in zip(views,dust)])
    A=[];W=[];aux=[];cache={};ptr={}
    for tag in ['H',*groups]:
        indices=[]
        for i,o in enumerate(ids):
            a,lim=curves[o];e=p.at[o,'MWEBV']
            if tag=='H':d=hist[o]['H']
            else:
                v=groups[tag]
                sel=np.fromstring(v.selected.iat[i],dtype=int,sep=' ')
                d=th.observed(a,sel,v.delay.iat[i],True)
            key=o,d.tobytes()
            if key not in cache:
                cache[key]=len(A)
                A.append(G.vec(d,lim,e)[0] if B.usable(d) else np.full(121,np.nan,'f'))
                W.append(represent(d,e));aux.append(dict(oid=o,arm=tag,**features(d,e),**joint(d,e)))
            indices.append(cache[key])
        ptr[tag]=np.array(indices)
        print(tag,len(A),flush=True)
    A=np.array(A);W=np.array(W);ok=np.isfinite(A).any(1)
    mat=pd.concat([matrices(h,sp).iloc[:4*len(h)],recovery(pd.DataFrame(aux))],ignore_index=True)
    z=np.load(J/'frozen.npz');out={};opt=bank();grid,labels,fam,src=opt
    saved=np.load(D/'training_likelihood.npz');ll=saved['log'];assert np.array_equal(saved['ids'],h.index)
    extra=[];aug=np.load(D/'augment.npz')
    for k in range(5):
        tr,ca,th0,te=roles(h,k);cal=p.index.isin(h.index[ca])&ok[:m];test=p.fold.to_numpy()==k;cut=z['cut'+str(k)]
        model,_=F.frozen(A[ok],k);old=np.full((len(A),3),1/3.);old[ok]=model(A[ok])
        s=np.column_stack([build(mat,y,tr,c,'compact',SOFT,True,False)[0] for c in range(2)])
        beta=adjust(old[:m],s[:m],t,cal)
        predictions={'raw':decide(old,cut),'compact':apply(old,s,beta,cut)}
        for seed0 in (186,812):
            ev=np.load(D/f'inference{seed0}.npz');assert np.array_equal(ev['ids'],ids)
            l=ev['evidence'];q=l[:,2:3]-l[:,:2]
            sc=((q-q[cal].mean(0))/q[cal].std(0).clip(.1)).clip(-3,3)
            coef=adjust(old[:m],sc,t,cal);u=test&ok[:m]
            record(out,'likelihood'+str(seed0),m,u,apply(old[:m][u],sc[u],coef,cut))
            extra.append(dict(fold=k,seed=seed0,coef=coef))
        tx=encode(X,tr);u=tx(X[tr]);lab=y[tr];diff,near=allocation(lab,u);memo={}
        for mode,seed in [('sed',71)]:
            model,idx,trace,synth,Y,counts=fit_augmented(mode,seed,k,tr,y,h,opt,ll,views,dust,X,tx,u,lab,diff,memo)
            pr=model.predict_proba(tx(W));q=np.log((pr[:,2:3]+.01)/(pr[:,:2]+.01))
            sc=((q-q[:m][cal].mean(0))/q[:m][cal].std(0).clip(.1)).clip(-3,3)
            b=adjust(old[:m],sc[:m],t,cal);predictions['balanced']=apply(old,sc,b,cut)
        for name,w in predictions.items():
            for tag,idx in ptr.items():
                use=test&ok[idx]
                record(out,name+'_'+tag,m,use,w[idx[use]])
        print('replay fold',k,flush=True)
    if secondary:
        for name in ['raw','compact','balanced']:
            np.testing.assert_allclose(out.pop(name+'_H'),np.load(D/'replay.npz')[name+'_H'],equal_nan=True,atol=1.e-8)
        for seed0 in (186,812):out.pop('likelihood'+str(seed0))
        np.savez_compressed(D/'secondary.npz',ids=ids,**out)
        return
    baseline=np.load(MROOT/'follow.npz');old_budget=np.load(MROOT/'budget.npz')
    for name in ['raw','compact']:
        for arm,prior in [('H','H'),('extra_prefix','direct'),('extra_first','after_first'),('extra_same','after_same'),('extra_opposite','after_opposite')]:
            np.testing.assert_allclose(out[name+'_'+arm],baseline[name+'_'+prior],equal_nan=True,atol=1.e-8)
        for arm in ['replace_same','replace_opposite']:
            out[name+'_old_'+arm]=old_budget[name+'_'+arm]
    np.testing.assert_allclose(out['balanced_H'],aug['sed'],equal_nan=True,atol=1.e-8)
    np.savez_compressed(D/'replay.npz',ids=ids,**out);table(extra,'evidence_fits')
if __name__=='__main__':run()

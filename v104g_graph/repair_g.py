"""Exploratory post-factorial correction. Keep the original odds if the graph has no differential information."""
from head_g import *
from inference_f import distribution,weights,summary,M
sys.path.insert(0,str(R/'v101_102d_replication'))
from common_d import U
from scipy.optimize import minimize_scalar
def odds(f,z,g,competitor,beta):
    # The other probability is invariant. The tilt vanishes if both classes predict the observations equally well.
    v=f.copy();lr=(z[:,2]-z[:,competitor]).clip(-2.,2.)
    base=np.log(f[:,2]/f[:,competitor]);a=expit(base+g*beta*lr);mass=f[:,2]+f[:,competitor]
    v[:,2]=mass*a;v[:,competitor]=mass*(1-a)
    return v
def go():
    check();h,Y,sp,ref,x,s,pts=samples();si=np.flatnonzero(sp);y=Y[sp];ok=s.usable.to_numpy();n=s.measured.to_numpy()
    known=np.load(F/'cut_inputs.npz')
    outputs={rule:{} for rule in ['fixed','pooled','sparse']};trace=[]
    for k in range(5):
        tr,ca,th,te=local_roles(h,sp,ok,k);idx=np.r_[ca,th,te];m=len(ca);r=m+len(th)
        model,_=B.frozen(x,k);p=model(x[idx].astype('f4'))
        np.testing.assert_allclose(p[r:],ref[sp][te,:3],atol=1e-8)
        dense=known['dense'+str(k)];dt=known['id'+str(k)]
        old=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz');orig=old['cutoffs'][old['keys'].tolist().index('conditional')]
        a=np.load(D/f'edges{k}.npz');assert np.array_equal(idx,a['idx'])
        z=a['scores'][:,-1];eff=a['ess'][:,-1]
        gate=.5*np.minimum(1.,eff.min(-1)/3)*np.minimum(1.,n[idx]/4)
        prior=np.load(D/f'learn{k}.npz')['prior']
        arms={'prior_only':update(p,np.broadcast_to(prior,p.shape),gate),'identity':p,'primary':blend(p,z,eff,prior,n[idx])}
        coef={}
        for c in (0,1):
            keep=B.cls[1-c]
            tag='retain_'+keep
            eligible=np.flatnonzero(y[ca]!=1-c)
            def objective(beta):
                v=odds(p[:m],z[:m],gate[:m],c,beta)
                return -np.log(v[eligible,y[ca[eligible]]].clip(1e-10)).sum()+.5*beta*beta
            slope=minimize_scalar(objective,bounds=(0.,1.),method='bounded').x
            arms[tag]=odds(p,z,gate,c,1.)
            arms[tag+'_fit']=odds(p,z,gate,c,slope)
            coef[tag+'_fit']=slope
            np.testing.assert_allclose(odds(p,np.zeros_like(z),gate,c,1.),p)
        arms['joint_odds']=softmax(np.log(p)+gate[:,None]*np.clip(z-z.max(1,keepdims=True),-2,0),axis=1)
        for name,v in arms.items():
            for rule,pack in outputs.items():
                if name not in pack:pack[name]=ref.copy()
                if rule=='fixed':cut=orig
                else:
                    t=y[th];val=v[m:r,2]
                    if rule=='pooled':t=np.r_[t,Y[dt]];val=np.r_[val,dense[:,2]]
                    cut=cutoff(t,val)
                    assert cut==U.Z.operating(t,val)['cut'] and U.Z.feasible(t,val>=cut)
                    if rule=='pooled':
                        dense_ix=(~sp)&(h.fold.to_numpy()==k)
                        pack[name][dense_ix]=decide(ref[dense_ix,:3],cut)
                pack[name][si[te]]=decide(v[r:],cut)
                trace.append(dict(key=name,rule=rule,fold=k,threshold=cut,beta=coef.get(name,None),closed=cut>1))
    out=[];effects=[];q=weights(y)
    ref_dist=distribution(y,ref[sp],q)
    for rule,pack in outputs.items():
        stored=np.load(D/(rule+'.npz'))
        np.testing.assert_allclose(pack['identity'],stored['frozen'],atol=1e-8,equal_nan=True)
        np.testing.assert_allclose(pack['primary'],stored[MAIN],atol=1e-8,equal_nan=True)
        np.savez_compressed(D/('repair_'+rule+'.npz'),ids=h.index.to_numpy(str),**pack)
        for key,v in pack.items():
            for label,use in [('sparse',sp),('combined',np.ones(len(h),bool))]:
                met=U.metric(Y[use],v[use]);valid=use&(v[:,3]>=0)
                p=v[valid,:3];t=Y[valid]
                for c,name in enumerate(B.cls):
                    met['loss_'+name]=-np.log(p[t==c,c].clip(1e-12)).mean()
                    if c==2:continue
                    a=t!=1-c;z=p[a,2]/(p[a,2]+p[a,c])
                    met['auc_vs_'+name]=auc(t[a]==2,z)
                out.append(dict(key=key,group=label,rule=rule,**met))
            if rule=='fixed':
                delta=distribution(y,v[sp],q)-ref_dist
                summary(delta,dict(key=key,base='frozen'),effects)
    table(trace,'repair_thresholds');table(effects,'repair_intervals')
    t=table(out,'repairs')
    print(t.query("group=='sparse' and rule=='fixed'")[['key','TP','FP','AP','low','macro_F1','loss','balanced','loss_Ibc','gates']].round(4).to_string(index=False))
if __name__=='__main__':go()

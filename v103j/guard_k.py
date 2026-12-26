"""Post hoc reliability diagnostics. No test label enters the corrective rule."""
from base_k import *
from scipy.optimize import minimize_scalar
def run():
    h,y,sp,ref,z,ix=setup();p=h[sp];t=y[sp];f=p.fold.to_numpy();valid=ix['H']>=0
    quota=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    a=csv('features');a=a[a.arm=='H'].set_index('oid').loc[p.index]
    s=np.load(D/'residuals.npz')['compact'];params=csv('fit_counts');coef=params[params['mode']=='compact'].set_index('fold').coef
    prior=np.load(D/'pred.npz');base=prior['H__control']
    u=csv('held_nights').dropna(subset=['estimate']).copy()
    u['index']=h.index.get_indexer(u.oid)
    assert u['index'].min()>=0 and u.oid.is_unique
    u['calibrated']=np.nan
    gate=[];out={}
    for k in range(5):
        tr,ca,th,ix0=roles(h,k);te=(f==k)&valid;prob=z['p'+str(k)][ix['H']];cut=z['cut'+str(k)]
        quality=np.zeros(len(p))
        for j0,(lo,hi) in enumerate([(0.,.015),(.015,.04),(.04,np.inf)]):
            relevant=u.sigma.between(lo,hi,inclusive='left')
            train=relevant&u['index'].isin(tr);test=relevant&u['index'].isin(ix0)
            v=u[train];b=minimize_scalar(lambda alpha:np.mean(abs(v.target-alpha*v.shrunk)),bounds=(0,1),method='bounded')
            alpha=b.x if b.fun<v.target.abs().mean() else 0.
            gate.append(dict(fold=k,low=lo,high=hi,n=len(v),scale=alpha))
            u.loc[test,'calibrated']=u.loc[test,'shrunk']*alpha
            quality[a.j_err.between(lo,hi,inclusive='left')]=alpha
        direct=a.w_evo.fillna(0.).to_numpy();both=np.maximum(direct,quality)
        sign=(s[:,0]*s[:,1]>0).astype(float)
        rules={'unrestricted':np.ones(len(p)),'measured':a.rate_any.to_numpy(float),'precise':a.rate_ok.to_numpy(float),
               'any_reliable':np.asarray((a.j_err<=.015)|a.rate_ok,float),'shrink':both,'consensus':sign,'shrink_consensus':both*sign,
               'confidence':np.maximum(a.w_evol.fillna(0.).to_numpy(),direct)}
        for name,w in rules.items():
            record(out,name,len(p),te,apply(prob[te],s[te]*w[te,None],coef[k],cut))
    np.testing.assert_allclose(out['unrestricted'],prior['H__compact'],atol=1.e-8,equal_nan=True)
    assert not u.calibrated.isna().any()
    table(gate,'shrink_factors');table(u,'calibrated_trends')
    obs=[]
    for name,x in [('all',u),*list(u.groupby('truth'))]:
        obs.append(dict(group=name,n=len(x),calibrated=abs(x.target-x.calibrated).mean(),flat=x.target.abs().mean(),soft=abs(x.target-x.shrunk).mean()))
    print(table(obs,'calibrated_error'))
    w=weights(t);rows=[];effects=[];old=distribution(t,base,w)
    for name,b in out.items():
        delta=distribution(t,b,w)-old;lo,hi=np.quantile(delta[1:,0],[.025,.975])
        rows.append(dict(guard=name,lo=lo,hi=hi,changed=sum(abs(b[:,2]-base[:,2])>1e-10),**metrics(t,b),**frontier(t,b,f,p.index.to_numpy(str),quota)))
        summary(delta,dict(guard=name),effects)
    table(effects,'guard_effects');np.savez_compressed(D/'guard_pred.npz',ids=p.index.to_numpy(str),**out)
    print(table(rows,'guard')[['guard','changed','TP','FP','AP','lo','hi','queueTP']].round(5))
if __name__=='__main__':run()

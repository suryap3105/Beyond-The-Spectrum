"""Like-for-like comparison of physical scores across redshift and history settings."""
from base_j import *
from benchmark_j import stats,matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
def evaluate(x,y,folds):
    s=np.full(len(y),np.nan)
    for tr,te in folds:
        assert not set(tr)&set(te)
        m=GaussianMixture(2,n_init=7,reg_covar=1e-6,random_state=27,max_iter=400).fit(x[tr])
        pt=m.predict_proba(x[tr])[:,1];col=int(pt[y[tr]==1].mean()>pt[y[tr]==0].mean())
        s[te]=m.predict_proba(x[te])[:,col]
    assert np.isfinite(s).all()
    return s
def run():
    lock();h,y,sp,ref=load();fit=csv('fitted');spec=csv('released_spec').set_index('oid')
    oracle=csv('oracle').set_index('oid');grid=csv('grid');grid=grid[grid.arm=='H'].set_index('oid')
    sub=h.index.intersection(oracle.index)
    for mode in ['spec','phot','none']:
        a=fit[fit['mode']==mode].set_index('oid')
        sub=sub.intersection(a[a.success&a.y.eq(oracle.y.reindex(a.index))].index)
    z=csv('redshift').set_index('oid');sub=sub[(spec.loc[sub,'true_z']-z.loc[sub,'z']).abs()<.005]
    tag=oracle.loc[sub,'arm'];labels=oracle.loc[sub,'y'].to_numpy()
    folds=[tuple(np.flatnonzero(sub.isin(h.index[j])) for j in (roles(h,k)[0],roles(h,k)[3])) for k in range(5)]
    def x(mode):
        a=fit[fit['mode']==mode].set_index('oid').loc[sub]
        return matrix(a)[:,:2]
    rows=[];results={};scores=[]
    for k in ['spec','phot','none']:
        results[k]=x(k)
    results.update(known_approx=oracle.loc[sub,['lfni','lv']].to_numpy(),unknown_H=grid.loc[sub,['lfni','lv']].to_numpy())
    for mode,x0 in results.items():
        pred=evaluate(x0,labels,folds)
        for obj,score in zip(sub,pred):scores.append(dict(oid=obj,mode=mode,score=score))
        for name,j in [('common',np.ones(len(sub),bool)),('well',tag.to_numpy()=='well'),('sparse',tag.to_numpy()=='sparse')]:
            rows.append(dict(pop=name,method=mode,**stats(labels[j],pred[j])))
    table(scores,'common_scores')
    for name,a in [('published',spec),('converged',spec[spec.success])]:
        folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=96).split(a,a.y,a.index))
        x0=matrix(a)[:,:2];t=a.y.to_numpy()
        for key,xx in [('original',x0),('clipped_nickel',np.c_[np.minimum(x0[:,0],0),x0[:,1]]),('flag_alone',(x0[:,0]<=0).astype(float))]:
            pred=evaluate(xx,t,folds) if xx.ndim==2 else xx
            rows.append(dict(pop=name,method=key,**stats(t,pred)))
    print(table(rows,'crossover')[['pop','method','n','Ibc','AUC','AP']].round(4).to_string(index=False))
    # Propagate two-epoch measurement errors. Zero time offsets and no systematics for the planning bound.
    a=csv('outcomes_pair');a=a[a.exact].copy();a['snr_change']=a.dc.abs()/a.err_dc
    a['sigma_delta_mag']=a.gap*a.err_dc
    a['sigma_band_2sig_003']=a.gap*.03/4
    a['factor_003']=(2*a.err_dc/.03)**2
    a['reference']=np.load(D/'pred.npz')['H__base'][h.index[sp].get_indexer(a.object_id),3]
    print('median',a[['snr_change','sigma_delta_mag','err_dc','factor_003']].median())
    table(a,'exact_ibc')
    ref=csv('template_spread')
    priors=[]
    for s,b in ref.groupby('subtype'):
        v=b.pivot(index='phase',columns='band',values='median')
        for t0 in [-5,0,5,10,15]:
            v0,v1=v.loc[t0],v.loc[t0+5];dc=(v1.g-v0.g)-(v1.rp-v0.rp)
            priors.append(dict(subtype=s,t0=t0,delta=dc,rate=dc/5,per_band_max_2sigma=abs(dc)/4,detectable=sum(a.err_dc*2<=abs(dc)/5)))
    table(priors,'sensitivity')
if __name__=='__main__':run()

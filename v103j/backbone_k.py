"""Secondary removal tests inside the original 121-column classifier. Restore original calibration for attribution."""
from base_k import *
from scipy.special import logit
from sklearn.base import clone
def run():
    h,y,sp,ref,z,idx=setup();p=h[sp];t=y[sp]
    v=np.load(R/'v102c/results/features.npz');n=len(h)
    assert np.array_equal(v['ids'][:n],h.index)
    blocks=['observer','measured','anchored','diagnostic']
    X=np.column_stack([v[k][:n] for k in blocks]).astype('f4');assert X.shape==(n,121)
    curves=joblib.load(F.C/'streams.joblib');views=joblib.load(J/'views.joblib')
    use=idx['H']>=0
    data=np.empty((len(p),121),'f4');data[:]=np.nan
    for j0,o in enumerate(p.index):
        if use[j0]:data[j0]=G.vec(views[o]['H'],curves[o][1],p.at[o,'MWEBV'])[0]
    f=csv('features');f=f[f.arm=='H'].set_index('oid').loc[h.index]
    old=np.load(J/'pred.npz')['H__base']
    out={};log=[];cols=np.arange(121);rem=[]
    for k in range(5):
        tr,ca,th,ix=roles(h,k);te=p.index.isin(h.index[ix])&use
        mdl=joblib.load(R/f'v104c/results/models/fit{k:02}.joblib');orig=mdl['models'][0]
        assert np.array_equal(mdl['groups'][0],tr)
        moments=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
        coef=moments['terms'][list(moments['keys']).index('conditional'),0,:,0]
        cut=z['cut'+str(k)]
        mat=pd.DataFrame(X[tr]);rho=mat.corr(method='spearman',min_periods=max(35,len(tr)//10))
        support=mat.notna().groupby(y[tr]).mean().min()
        good=[];decol=[]
        for c in cols:
            if support[c]<.10 or mat[c].nunique()<2:
                rem.append(dict(fold=k,channel=c,reason='support',other=-1,rho=np.nan));continue
            good.append(c);high=[j for j in decol if abs(rho.at[j,c])>=.95]
            if high:
                rem.append(dict(fold=k,channel=c,reason='correlation',other=high[0],rho=rho.at[high[0],c]));continue
            decol.append(c)
        specs={'original':cols,'support':good,'decorrelated':decol,'remove_measured':np.r_[0:94,102:121],'remove_anchored':np.r_[0:102,107:121],'remove_diagnostics':cols[:107],'observer_only':cols[:94],'remove_repeats':np.r_[0:98,102:121],'only_measured':cols,'only_signal':cols}
        for name,cc in specs.items():
            train=tr
            if name in ('only_measured','only_signal'):
                ok=f['rate_any' if name=='only_measured' else 'rate_strong'].to_numpy()
                train=tr[ok[tr]]
            lab=y[train];w=1/np.sqrt(np.bincount(lab)[lab]);w/=w.mean();j0=lab!=1
            a=clone(orig['flat']);b=clone(orig['cond'])
            a.fit(X[train][:,cc],lab,sample_weight=w)
            b.fit(X[train[j0]][:,cc],(lab[j0]==2).astype(int),sample_weight=w[j0]/w[j0].mean())
            q=data[te][:,cc]
            proba=a.predict_proba(q);s=b.predict_proba(q)[:,1]
            v1=proba[:,1];v2=(1-v1)*s
            core=expit(logit((v1+v2).clip(1.e-12,1-1.e-12))*coef[0]);r=expit(logit((v2/(v1+v2)).clip(1.e-12,1-1.e-12))*coef[1])
            pred=decide(np.c_[1-core,core*(1-r),core*r],cut)
            if name=='original':np.testing.assert_allclose(pred,old[te],atol=1.e-8)
            record(out,name,len(t),te,pred)
            log.append(dict(fold=k,variant=name,parents=len(train),ibc=sum(lab==2),features=len(cc)))
        print('base fit',k,flush=True)
    table(log,'base_fits');table(rem,'base_removed')
    np.savez_compressed(D/'base_pred.npz',ids=p.index.to_numpy(str),**out)
if __name__=='__main__':run()

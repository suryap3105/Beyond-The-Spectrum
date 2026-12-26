"""Paired event-level checks, feature ablations, and raw-input inference replay."""
from precision_inference import *
from precision_metrics import CACHE,baseline,decision,cohort,metric
from precision_data import meta,bank,thin_prefixes
from precision_trade import prob,read
from sklearn.metrics import roc_auc_score
from uncertainty import paired

def make_data(info,view,extended):
    x=bank(info.index,90,view,more=extended)
    t=[bank(info.index,day,view,more=extended) for day in [30,60]]
    s=pd.read_parquet(DEST/f'sed_{view}.parquet').loc[info.index].copy()
    if not extended:
        keys=[k for k in s if k.startswith('sed_')]
        mask=info.z.isna()
        s.loc[mask,keys]=s.loc[mask,['blind_'+k[4:] for k in keys]].values
    return x,t,s

def supplemental_tests(d,out,x,s,tag):
    labels=d.y.to_numpy()
    b=d.label.eq('SN IIb')
    good=(d.y==1)|b
    assert good.sum()==141
    risk=d[['routed_boundary_'+str(j) for j in [30,60,90]]].mean(axis=1)
    a=paired_input(x,True)
    z=s.sed_IIb_Ibc_loss
    gate=a.free_cool_gain
    q=out['mean_screen']
    # No threshold on these scores is learned from these data.
    tests={'expert':-risk,'template':z,'cool_gain':-gate,'old':d.final,
           'pool':q.Ibc,'IIb_risk_adjusted':q.Ibc*(1-risk)}
    results=[]
    for name,v in tests.items():
        reject=v<0 if name=='template' else (v<-.1 if name=='cool_gain' else v<-.2 if name=='expert' else v<0)
        results.append(dict(panel=tag,test=name,AUC=roc_auc_score(labels[good],v[good]),
            reject_IIb=int((reject&b&d.old_cut).sum()),reject_preserved=int((reject&d.preserve).sum())))
    return results

def replay():
    d=baseline()
    p=cohort().loc[d.index]
    _,vis=meta()
    earlier=read('pair_all',d)
    o=read('screen',d)
    thin_prefixes()
    scores=[]
    diag=[]
    for tag,view,extend in [('base','base',True),('original_input','base',False),('thin','thin',True)]:
        y=d if view=='base' else pd.read_csv(CACHE/'thin_ZTF.csv',index_col='parent',float_precision='round_trip').loc[d.index]
        assert np.array_equal(y.y,d.y)
        old=pd.DataFrame(prob(y,'final'),index=d.index,columns=CL)
        x,t,s=make_data(p,view,extend)
        out=predict_cached(x,t,s,old)
        results=pd.concat(out,axis=1)
        results.to_parquet(DEST/f'calls_{tag}.parquet')
        print('scored',tag,flush=True)
        if tag=='base':
            for name in ['free','fixed']:
                np.testing.assert_allclose(out[name][CL],prob(earlier,name),atol=1e-12)
            np.testing.assert_allclose(out['screen'][CL],o[CL],atol=1e-12)
            keys=list(dict.fromkeys(p.loc[idx].index[0] for idx in [
                p.z.notna(),p.catalog.isna(),p.z.isna()&p.catalog.notna(),p.n<14,p.n>=20,p.bands==p.bands.min()]))
            info=p.loc[keys,['ext0','ext1','catalog']].rename(columns={'catalog':'z'})
            for batch in [keys]+[[k] for k in keys]:
                q=predict({k:vis[k] for k in batch},info.loc[batch],old.loc[batch])
                for k,b in q.items():
                    np.testing.assert_allclose(b[CL],out[k].loc[batch,CL],atol=1e-11,rtol=1e-10)
            print('verified raw single and batch',len(keys),flush=True)
        diag+=supplemental_tests(y.assign(old_cut=d.old_cut,preserve=d.preserve),out,x,s,tag)
        for name,f in out.items():
            for group,mask in [('all',d.n>=1),('sparse',d.n<14),('dense',d.n>=14)]:
                g=d.loc[mask].copy()
                v=f.loc[mask]
                scores.append(dict(arm=name,view=tag,group=group,N=len(g),positive=g.y.sum(),
                                   AP=metric(g,v.Ibc,name)['AP'],**decision(g,v.cost)))
    a=pd.DataFrame(scores)
    a.to_csv(DEST/'stress.csv',index=False)
    print(a.query("arm in ['screen','mean_screen','original']")[['arm','view','group','AP','tp','fp','retained','IIb']].round(4).to_string(index=False),flush=True)
    b=pd.DataFrame(diag)
    b.to_csv(DEST/'iib.csv',index=False)
    print(b.query("panel=='base'").round(4).to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        replay()


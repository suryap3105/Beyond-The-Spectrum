"""Class priors and fixed workload. No fitting to any held predictions."""
from phase import published, OUT, np, pd, stats
from uncertainty import paired
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score
from common import OA, SEEDS, encode
from sklearn.ensemble import ExtraTreesClassifier
from joblib import Parallel,delayed


def correct(z):
    d=published(z)
    prob=d[['pSNIa','pSNII','pSNIIn','pSLSNI','pSNIbc']].values
    tally=pd.crosstab(d.Fold,d.Label)
    counts=(tally.sum(axis=0)-tally).loc[d.Fold].values
    q=prob*counts
    d['prior_corrected']=q[:,4]/q.sum(axis=1)
    d['decision']=prob.argmax(1)==4
    print('Original macro, accuracy',f1_score(d.Label,prob.argmax(1),average='macro'),np.mean(d.Label==prob.argmax(1)))
    return d


def fixed(y,p,k):
    rank=pd.Series(np.asarray(p)).rank(ascending=False,method='max')
    return int(y@(rank.values<=k))


def multiclass(survey):
    p=pd.read_csv(OA/'results/parents.csv',index_col='parent')
    v=pd.read_parquet(OA/'data/views.parquet')
    ids=p[(p.survey==survey)&(p.status=='train')].index
    later=p[(p.survey==survey)&(p.status=='later')].index
    tr=v[v.parent.isin(ids)]
    te=v[v.parent.isin(later)&(v.view=='base')]
    raw=[]
    for prefix in [('shape_',),('shape_','obs_')]:
        cols=[k for k in tr if k.startswith(prefix)]
        x,t=encode(tr[cols],te[cols])
        for seed in SEEDS:
            model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=15,random_state=seed,n_jobs=1)
            model.fit(x,p.loc[tr.parent,'family'].values)
            raw.append(model.predict_proba(t))
    pred=pd.DataFrame(np.mean(raw,axis=0),columns=model.classes_,index=te.parent)
    d=pd.read_csv(OUT/(survey+'_scores.csv.gz')).query("survey==origin and view=='base'").set_index('parent')
    np.testing.assert_allclose(pred.Ibc,d.loc[pred.index,'OANet'],atol=1e-12)
    pred=pred.join(p.family)
    pred.to_csv(OUT/(survey+'_multiclass.csv'))
    top=pred[model.classes_].idxmax(axis=1)
    print(survey,'macro F1',f1_score(pred.family,top,average='macro'),'accuracy',np.mean(top==pred.family))
    print(pd.crosstab(pred.family,top),flush=True)


def run():
    ztf=pd.read_csv(OUT/'ZTF_scores.csv.gz',float_precision='round_trip').query("origin==survey & view=='base'").set_index('oid')
    assert ztf.index.is_unique
    rows=[]
    ints=[]
    for z in [False,True]:
        sp=correct(z)
        tag='folds_z' if z else 'folds_noz'
        d=pd.read_csv(OUT/(tag+'.csv'),index_col='oid',float_precision='round_trip').join(sp[['decision','prior_corrected','Label','pSNIbc']],validate='1:1')
        np.testing.assert_allclose(d.Superphot,d.pSNIbc,atol=1.e-12)
        ints+=paired(d,d.Fold.values,tag,'prior_corrected',['pair'])
        local=ztf.join(sp,how='inner',validate='1:1')
        assert local.y.eq(local.Label.eq(4)).all()
        for name,g,arms in [(tag,d,['pair','GBM','balanced','host']),('survey_'+tag,local,['OANet','phys_pair','phys_blend','z_GBM'])]:
            k=int(g.decision.sum())
            for arm in ['pSNIbc','prior_corrected']+arms:
                p=g[arm].to_numpy()
                y=g.y.to_numpy()
                rank=pd.Series(p).rank(ascending=False,method='max').values
                selected=rank<=k
                rows.append(dict(panel=name,arm=arm,calls=k,hits_at_calls=int(y@selected),
                                 used=int(selected.sum()),hits_30=fixed(y,p,30),hits_100=fixed(y,p,100),
                                 **stats(y,g.year,p)))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'workload.csv',index=False)
    pd.DataFrame(ints).to_csv(OUT/'prior_intervals.csv',index=False)
    print(out[['panel','arm','N','positives','AP','Brier','R02','calls','hits_at_calls','hits_30','hits_100','hits']].round(4).to_string(index=False),flush=True)
    Parallel(n_jobs=2)(delayed(multiclass)(s) for s in ['ATLAS','ZTF'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

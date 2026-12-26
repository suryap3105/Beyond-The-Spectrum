"""Exploratory follow-up. Multiple training seeds, prefix training, development replication."""
import warnings
from survey import meta, templates, morphology, OUT, OA, np, pd, stats, CL, shape, SEEDS
from learn import boost,trees
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed

def predict(train,test,curves,info,z,seeds):
    y=train.family.map(CL.index).values
    table=pd.concat([train,test],ignore_index=True)
    m=info.loc[table.parent].reset_index()
    extra=morphology(table,m)
    features=[table.filter(regex='^shape_').values,extra.filter(regex='^(?!dist)').values]
    # No class-specific template in the very earliest low-support folds.
    if min(np.bincount(y))>=5:
        features.append(templates(train,test,curves))
    if z:
        features.append(extra.filter(regex='^dist').values)
    x,t=np.split(np.column_stack(features),[len(y)])
    predictions={}
    for seed in seeds:
        tree=trees(x,y,t,seed=seed)[:,2]
        flat=boost(seed).fit(x,y).predict_proba(t)[:,2]
        odds=[]
        for neg in (0,1):
            keep=y!=1-neg
            raw=boost(seed).fit(x[keep],y[keep]==2).predict(t,raw_score=True)
            odds.append(np.exp(-np.clip(raw,-30,30)))
        pair=1/(1+odds[0]+odds[1])
        for arm,p in [('pair',pair),('blend',(pair+flat+tree)/3),('GBM',flat)]:
            predictions[arm+'_'+str(seed)]=p
    res=pd.DataFrame(predictions,index=test.parent)
    for arm in ['pair','blend','GBM']:
        res[arm]=res[[arm+'_'+str(seed) for seed in seeds]].mean(axis=1)
    return res


def work(survey,year,day):
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    p,curves=meta()
    here=OA/'models/research_v2'
    r=pd.read_csv(here/'folds.csv')
    r=r[(r.fold==f'{survey}_{year}')&(r.survey==survey)]
    assert r.parent.is_unique
    ids=r.loc[r.role=='train','parent']
    later=r.loc[r.role=='assessment','parent']
    assert not set(ids)&set(later)
    assert (p.loc[ids,'start']+90).max()<p.loc[later,'start'].min()
    raw=pd.read_parquet(OA/'data/views.parquet').query("view=='base'")
    if day<90:
        curve_ids=list(ids)+list(later)
        curves={k:curves[k][curves[k][:,0]<=curves[k][0,0]+day] for k in curve_ids}
        raw=pd.DataFrame([dict(parent=k,view='base',**shape(x)) for k,x in curves.items()]).reindex(columns=raw.columns)
    tr=raw[raw.parent.isin(ids)].copy()
    tr['family']=tr.parent.map(p.family)
    te=raw[raw.parent.isin(later)]
    assert len(tr)==len(ids) and len(te)==len(later)
    out=p.loc[te.parent,['year','survey','y','label','n']].copy()
    with threadpool_limits(limits=1):
        for z in [False,True]:
            res=predict(tr,te,curves,p,z,SEEDS)
            out=out.join(res.add_prefix('z_' if z else 'phys_'))
    if day==90 and year==2021:
        original=pd.read_csv(OUT/(survey+'_scores.csv.gz')).query("origin==survey & view=='base'").set_index('parent')
        for key in ['phys_blend','z_GBM','phys_pair']:
            np.testing.assert_allclose(original.loc[out.index,key],out[key+'_19'],atol=1.e-10,err_msg=key)
    out['window']=day
    out['split']='development' if year<2021 else 'later'
    print(survey,year,day,len(out),flush=True)
    return out


def run():
    parts=Parallel(n_jobs=3)(delayed(work)(s,y,day) for s in ('ATLAS','ZTF')
                            for y,day in [(2019,90),(2020,90),(2021,90),(2021,30),(2021,60)])
    d=pd.concat(parts)
    preds=pd.read_csv(OA/'models/research_v2/predictions.csv').query('survey==origin').set_index('parent')
    d=d.join(preds[['OANet','Villar','fusion']])
    d.to_csv(OUT/'robust.csv.gz')
    results=[]
    arms=[k for k in d if k.startswith(('phys_','z_'))]
    for (survey,split,day),g in d.groupby(['survey','split','window']):
        for arm in arms+(['OANet','Villar','fusion'] if day==90 else []):
            results.append(dict(survey=survey,split=split,window=day,arm=arm,**stats(g.y,g.year,g[arm])))
    for s,g in d[d.split=='later'].groupby('survey'):
        p=g.groupby(level=0)[arms].mean()
        p=p.join(g[g.window==90][['y','year']])
        assert (g.groupby(level=0).size()==3).all()
        for arm in arms:
            results.append(dict(survey=s,split='later',window='mean',arm=arm,**stats(p.y,p.year,p[arm])))
    frame=pd.DataFrame(results)
    frame.to_csv(OUT/'robust_metrics.csv',index=False)
    print(frame[frame.arm.isin(['phys_blend','phys_pair','OANet','z_GBM'])][
        ['survey','split','window','arm','AP','Brier','hits']].round(4).to_string(index=False))

if __name__=='__main__':
    run()

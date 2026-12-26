"""Post hoc IIb diagnosis. Separate internal class or double the weight of IIb.
The positive class, training parents, review budget, and historical split stay fixed.
"""
from classifier import ResearchClassifier,meta,np,pd,OUT,OA,CL,SEEDS,stats,boost,threadpool_limits
from joblib import Parallel,delayed
import warnings


def test(survey):
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    p,c=meta()
    tr=p[(p.survey==survey)&(p.status=='train')]
    te=p[(p.survey==survey)&(p.status=='later')]
    is_b=tr.label.eq('SN IIb').values
    y=tr.family.map(CL.index).values
    assert np.all(y[is_b]==1)
    result=pd.read_csv(OUT/(survey+'_queue.csv'),index_col='parent').loc[te.index]
    predictions={}
    for z in [False,True]:
        model=ResearchClassifier(survey,30,z)
        model.schema=pd.read_parquet(OA/'data/views.parquet').columns
        x=model.design({k:c[k] for k in tr.index},tr,True)
        t=model.design({k:c[k] for k in te.index},te[['ext0','ext1','z']])
        for name,target,weight in [('three',y,None),('separate',np.where(is_b,3,y),None),
                                   ('double',y,1.+is_b)]:
            values=[boost(seed).fit(x,target,sample_weight=weight).predict_proba(t)[:,2] for seed in SEEDS]
            score=np.mean(values,axis=0)
            if not z:
                predictions[name]=score
            else:
                predictions[name]=np.where(te.z.notna(),score,predictions[name])
    r=pd.read_csv(OUT/'robust.csv.gz').query("survey==@survey & window==30 & split=='later'").set_index('parent').loc[te.index]
    np.testing.assert_allclose(predictions['three'],r.z_GBM.where(te.z.notna(),r.phys_GBM),atol=1.e-10)
    # Change only the flat classifier contribution to the three-model mixture
    for name,score in predictions.items():
        result[name]=score
        result['blend_'+name]=result.routed+(score-predictions['three'])/3
    rows=[]
    for arm in ['base','d30','routed','three','separate','double','blend_separate','blend_double']:
        keep=result.groupby('year')[arm].rank(method='max',ascending=False)<=10
        old=result.routed_rank<=10
        b=te.label.eq('SN IIb')
        rows.append(dict(survey=survey,arm=arm,train_IIb=is_b.sum(),test_IIb=b.sum(),IIb_FP=(b&keep).sum(),
                         Ia_FP=(te.family.eq('Ia')&keep).sum(),other_II_FP=(te.family.eq('II')&~b&keep).sum(),
                         new=te.loc[keep&~old,'y'].sum(),lost=te.loc[~keep&old,'y'].sum(),
                         **stats(te.y,te.year,result[arm])))
    return rows


if __name__=='__main__':
    with threadpool_limits(limits=1):
        df=pd.DataFrame([r for s in ['ATLAS','ZTF'] for r in test(s)])
    print(df[['survey','arm','train_IIb','test_IIb','AP','Brier','hits','IIb_FP','Ia_FP','other_II_FP','new','lost']].round(4).to_string(index=False))
    df.to_csv(OUT/'boundary.csv',index=False)

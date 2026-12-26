"""Route to a redshift-assisted model only when a usable redshift was supplied."""
import warnings
from classifier import ResearchClassifier,meta,OUT,CL,pd,np,f1_score,stats,threadpool_limits
from fits import thin
from joblib import Parallel,delayed
from phase import published


class Routed:
    def __init__(self,survey,window=30):
        self.primary=ResearchClassifier(survey,window,True)
        self.fallback=ResearchClassifier(survey,window,False)

    def fit(self):
        self.primary.fit()
        self.fallback.fit()
        return self

    def predict(self,visits,info,arm='blend'):
        if set(visits)!=set(info.index) or not info.index.is_unique or not visits:
            raise ValueError('Pass a nonempty batch with one row per event')
        mask=info.z.between(.0001,.5).fillna(False) if 'z' in info else pd.Series(False,index=info.index)
        frames=[]
        for ids,model in [(info.index[mask],self.primary),(info.index[~mask],self.fallback)]:
            if len(ids):
                frames.append(model.predict({k:visits[k] for k in ids},info.loc[ids])[arm])
        return pd.concat(frames).loc[list(visits)]

    def decide(self,p,power=.5):
        return (p/self.primary.prior**power).idxmax(axis=1)


def rank(d,key):
    return d.groupby('year')[key].rank(ascending=False,method='max')


def run(survey):
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    d,curves=meta()
    d=d[(d.survey==survey)&(d.status=='later')].copy()
    visits={k:curves[k] for k in d.index}
    v=pd.read_csv(OUT/(survey+'_scores.csv.gz'),float_precision='round_trip').query('survey==origin')
    for view in ['base','thin','d30']:
        d[view]=v[v.view==view].set_index('parent').OANet
    robust=pd.read_csv(OUT/'robust.csv.gz',float_precision='round_trip')
    ref=robust.query("window==30 & survey==@survey & split=='later'").set_index('parent')
    info=d[['ext0','ext1','z']]
    with threadpool_limits(limits=1):
        model=Routed(survey).fit()
        p=model.predict(visits,info)
        flat=model.predict(visits,info,arm='GBM')
        np.testing.assert_allclose(flat.Ibc,ref.z_GBM.where(info.z.notna(),ref.phys_GBM).loc[d.index],atol=1.e-10)
        d['flat']=flat.Ibc
        d['thin_flat']=model.predict({k:thin(x,k) for k,x in visits.items()},info,arm='GBM').Ibc
        np.testing.assert_allclose(p.Ibc,ref.z_blend.where(info.z.notna(),ref.phys_blend).loc[d.index],atol=1.e-10)
        missing=model.predict(visits,info.drop(columns='z'))
        np.testing.assert_allclose(missing.Ibc,ref.loc[d.index,'phys_blend'],atol=1.e-10)
        for power in (0,.5,1):
            d['decision_'+str(power)]=model.decide(p,power)
        d['routed']=p.Ibc
        d['no_z']=missing.Ibc
        d['thin_routed']=model.predict({k:thin(x,k) for k,x in visits.items()},info).Ibc
        d['thin_no_z']=model.predict({k:thin(x,k) for k,x in visits.items()},info.drop(columns='z')).Ibc
    d['n30']=[(x[:,0]<=x[0,0]+30).sum() for x in visits.values()]
    for key in ['base','thin','d30','routed','no_z','thin_routed','thin_no_z','flat','thin_flat']:
        d[key+'_rank']=rank(d,key)
    d['change']=np.select([(d.base_rank<=10)&(d.routed_rank>10),(d.base_rank>10)&(d.routed_rank<=10),
                           (d.base_rank<=10)&(d.routed_rank<=10)],['lost','added','retained'],default='outside')
    d=d[['year','label','family','n','n30','y','oid','change']+[k for k in d if k.startswith(
        ('decision_','base','thin','d30','routed','no_z','flat'))]].copy()
    d.to_csv(OUT/(survey+'_queue.csv'),index_label='parent')
    rows=[]
    for key in ['base','thin','d30','routed','no_z','thin_routed','thin_no_z','flat','thin_flat']:
        rows.append(dict(survey=survey,arm=key,**stats(d.y,d.year,d[key])))
    for key in ['base','routed','no_z','flat']:
        altered='thin' if key=='base' else 'thin_'+key
        kept=d[key+'_rank'].le(10)&d[altered+'_rank'].le(10)
        print(survey,key,'stable hits after thinning',int(d.y@kept),flush=True)
    for power in (0,.5,1):
        guess=d['decision_'+str(power)]
        pos=guess=='Ibc'
        hit=int(pos@d.y)
        rows.append(dict(survey=survey,arm='decision_'+str(power),macro=f1_score(d.family,guess,average='macro'),
                         accuracy=(guess==d.family).mean(),TP=hit,FP=pos.sum()-hit,F1=2*hit/(d.y.sum()+pos.sum())))
    if survey=='ZTF':
        for z in [False,True]:
            a=published(z)
            match=d.join(a,on='oid',how='inner',validate='1:1')
            assert match.y.eq(match.Label.eq(4)).all()
            for key in ['pSNIbc','base','no_z','routed','flat']:
                rows.append(dict(survey=survey,arm='matched_'+str(z)+'_'+key,**stats(match.y,match.year,match[key])))
    return rows


if __name__=='__main__':
    results=Parallel(n_jobs=2)(delayed(run)(survey) for survey in ('ATLAS','ZTF'))
    df=pd.DataFrame([r for batch in results for r in batch])
    df.to_csv(OUT/'routing.csv',index=False)
    print(df[['survey','arm','AP','Brier','hits','macro','accuracy','TP','FP','F1']].round(4).to_string(index=False))

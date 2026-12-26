"""Research-only survey classifier. Fit on early parents and score event batches independently.

Pass the filtered positive detections in OANet 0.9 native units, already restricted to
the catalogue episode. Each array is [mjd, blue=0 or red=1, flux, sigma].
metadata is indexed by parent with ext0, ext1 in magnitudes, plus z if available.
No target identifiers or labels are model inputs. The optional catalogue run is
retrospective and does not establish real-time redshift availability.
"""
import warnings
from survey import (np,pd,OA,OUT,CL,SEEDS,shape,morphology,template,templates,meta,
                    threadpool_limits)
from learn import boost
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score,log_loss
from common import stats


class ResearchClassifier:
    def __init__(self,survey,window=30,redshift=False):
        if survey not in ('ATLAS','ZTF') or window not in (30,60,90):
            raise ValueError('Use ATLAS or ZTF, and a 30, 60 or 90 day window')
        self.survey,self.window,self.redshift=survey,window,redshift

    def clip(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=4 or not len(x):
            raise ValueError('Need at least one detection with four fields')
        x=x[np.argsort(x[:,0],kind='stable')]
        x=x[x[:,0]<=x[0,0]+self.window]
        if (not np.isfinite(x).all() or not np.isin(x[:,1],[0,1]).all()
                or np.any(x[:,3]<=0) or np.any(x[:,2]<5*x[:,3])):
            raise ValueError('Expected filtered positive detections with S/N >= 5')
        return x

    def design(self,visits,info,training=False):
        if not info.index.is_unique or set(info.index)!=set(visits):
            raise ValueError('Require one metadata row per light curve')
        order=list(visits)
        curves={k:self.clip(visits[k]) for k in order}
        s=pd.DataFrame([dict(parent=k,view='base',**shape(curves[k])) for k in order]).reindex(columns=self.schema)
        m=info.loc[order,['ext0','ext1']].reset_index(drop=True)
        m['zp']=23.9 if self.survey=='ATLAS' else 27.5
        m['z']=np.nan
        if self.redshift and 'z' in info:
            z=info.loc[order,'z'].reset_index(drop=True)
            m['z']=z.where(z.between(.0001,.5))
        extra=morphology(s,m)
        if training:
            s['family']=info.loc[order,'family'].values
            profiles,self.centers=templates(s,None,curves,training_only=True)
        else:
            profiles=np.array([template(curves[k],self.centers) for k in order])
        features=[s.filter(regex='^shape_').values,extra.filter(regex='^(?!dist)').values,profiles]
        if self.redshift:
            features.append(extra.filter(regex='^dist').values)
        return np.column_stack(features)

    def clean(self,x):
        a=x[:,self.valid]
        return np.c_[np.where(np.isnan(a),self.center,a),np.isnan(a[:,self.missing])]

    def fit(self):
        p,c=meta()
        # Read schema, then restrict values and labels to historical training only.
        self.schema=pd.read_parquet(OA/'data/views.parquet').columns
        p=p[(p.survey==self.survey)&(p.status=='train')]
        x=self.design({k:c[k] for k in p.index},p,True)
        self.valid=np.isfinite(x).any(axis=0)
        self.center=np.nanmedian(x[:,self.valid],axis=0)
        self.missing=np.isnan(x[:,self.valid]).any(axis=0)
        y=p.family.map(CL.index).values
        self.prior=np.bincount(y)/len(y)
        self.fits=[]
        for seed in SEEDS:
            forest=ExtraTreesClassifier(n_estimators=320,min_samples_leaf=3,random_state=seed,n_jobs=1)
            forest.fit(self.clean(x),y)
            flat=boost(seed).fit(x,y)
            heads=[]
            for neg in [0,1]:
                use=(y==neg)|(y==2)
                heads.append(boost(seed).fit(x[use],y[use]==2))
            self.fits.append((forest,flat,heads))
        return self

    def predict(self,visits,info):
        x=self.design(visits,info)
        pair,blend,flat_scores=[],[],[]
        for forest,flat,heads in self.fits:
            odds=[np.exp(-np.clip(h.predict(x,raw_score=True),-30,30)) for h in heads]
            q=np.column_stack([*odds,np.ones(len(x))])
            q/=q.sum(axis=1,keepdims=True)
            pair.append(q)
            flat_scores.append(flat.predict_proba(x))
            blend.append((forest.predict_proba(self.clean(x))+flat_scores[-1]+q)/3)
        out={}
        for key,p in [('pair',pair),('blend',blend),('GBM',flat_scores)]:
            out[key]=pd.DataFrame(np.mean(p,axis=0),index=list(visits),columns=CL)
        return out


def verify(survey):
    p,curves=meta()
    p=p[(p.survey==survey)&(p.status=='later')]
    d=pd.read_csv(OUT/'robust.csv.gz')
    old=d[(d.survey==survey)&(d.split=='later')]
    y=p.family.map(CL.index).values
    metrics=[]
    with warnings.catch_warnings(),threadpool_limits(limits=1):
        warnings.filterwarnings('ignore',message='X does not have valid feature names')
        for window,z in [(30,True),(30,False),(90,False)]:
            model=ResearchClassifier(survey,window,z).fit()
            pred=model.predict({k:curves[k] for k in p.index},p[['ext0','ext1','z']])
            k=p.index[0]
            one=model.predict({k:curves[k][::-1]},p.loc[[k],['ext0','ext1','z']])
            for name,t in pred.items():
                arm=('z_' if z else 'phys_')+name
                check=old[old.window==window].set_index('parent').loc[t.index,arm]
                np.testing.assert_allclose(check,t.Ibc,rtol=0,atol=1e-10)
                np.testing.assert_allclose(one[name].values[0],t.loc[k].values,rtol=0,atol=1e-10)
                np.testing.assert_allclose(t.sum(axis=1),1,rtol=0,atol=1e-12)
                for power in (0.,.5,1.):
                    hard=(t.values/model.prior**power).argmax(1)
                    pos=(hard==2)
                    tp=int(pos@p.y)
                    metrics.append(dict(survey=survey,window=window,arm=arm,power=power,
                        macro_F1=f1_score(y,hard,average='macro'),micro=np.mean(hard==y),
                        Ibc_F1=2*tp/(p.y.sum()+pos.sum()),call_TP=tp,call_FP=pos.sum()-tp,
                        multiclass_logloss=log_loss(y,t.values),**stats(p.y,p.year,t.Ibc)))
            print('Verified',survey,window,z,len(p),flush=True)
    return metrics

if __name__=='__main__':
    from joblib import Parallel,delayed
    rows=Parallel(n_jobs=2)(delayed(verify)(s) for s in ['ATLAS','ZTF'])
    pd.DataFrame([r for part in rows for r in part]).to_csv(OUT/'decisions.csv',index=False)

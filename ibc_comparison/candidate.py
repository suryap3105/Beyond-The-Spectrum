"""Locally fitted research candidate and explicit capacity-limited review policies."""
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pivot_model import CACHE,CL,features,route,validate,probs
from classifier import ResearchClassifier,OA,SEEDS,meta,boost


def train_legacy():
    # Exactly the five earlier 30-day redshift GBMs with their original feature order.
    d,c=meta()
    tr=d.query("survey=='ZTF' and status=='train'")
    obj=ResearchClassifier('ZTF',30,True)
    obj.schema=pd.read_parquet(OA/'data/views.parquet').columns
    x=obj.design({k:c[k] for k in tr.index},tr,True)
    obj.flats=[boost(seed).fit(x,tr.family.map(CL.index).values) for seed in SEEDS]
    joblib.dump(obj,CACHE/'early_flat.joblib',compress=3)


def allocate(scores,n,year,budget=10,sparse_slots=0):
    """Separate capacity for <14 visits, then fill vacancies from remaining scores.
    A boundary tie is excluded as a whole. No use of labels or follow-up beyond scoring time.
    """
    if not isinstance(scores,pd.Series) or not scores.index.is_unique or not np.isfinite(scores).all():
        raise ValueError('Finite score per parent required')
    if not 0<=sparse_slots<=budget or int(sparse_slots)!=sparse_slots or int(budget)!=budget:
        raise ValueError('Invalid capacity')
    d=pd.DataFrame(dict(score=scores,n=n,year=year),index=scores.index)
    if d.isna().any().any() or (d.n<1).any():
        raise ValueError('Missing year or visit count')
    if not sparse_slots:
        return scores.groupby(d.year).rank(method='max',ascending=False)<=budget
    select=pd.Series(False,index=d.index)
    for _,g in d.groupby('year'):
        sparse=g.n.lt(14)
        for mask,num in [(sparse,sparse_slots),(~sparse,budget-sparse_slots)]:
            q=g[mask].score
            select.loc[q.index]=q.rank(method='max',ascending=False)<=num
        if sparse.sum()<sparse_slots or (~sparse).sum()<budget-sparse_slots:
            left=budget-select.loc[g.index].sum()
            q=g[~select.loc[g.index]].score
            select.loc[q.index]=q.rank(method='max',ascending=False)<=left
    return select


def combine(survey,available,blind,withz,early):
    if survey=='ATLAS':
        return np.where(available[:,None],withz[90][0],blind[90][0])
    # Unassisted ZTF uses the full 90-day physical model and the one without the shock branch.
    free=np.mean(blind[90],axis=0)
    if not available.any():
        return free
    multi=np.mean([p for day in (30,60,90) for p in withz[day]],axis=0)
    return np.where(available[:,None],.5*(early+multi),free)


class Candidate:
    """Forecast on a supplied batch of positive detections, 90 days from first trigger."""
    def __init__(self,survey):
        if survey not in ['ZTF','ATLAS']:
            raise ValueError('Choose ZTF or ATLAS')
        self.survey=survey
        self.cache={}

    def get(self,name):
        if name not in self.cache:
            self.cache[name]=joblib.load(CACHE/(name+'.joblib'))
        return self.cache[name]

    def predict(self,visits,info,no_z=False):
        if not visits or not info.index.is_unique or set(visits)!=set(info.index):
            raise ValueError('Need one metadata row per parent')
        keys=list(visits)
        info=info.loc[keys]
        z=pd.Series(np.nan,index=keys)
        if 'z' in info and not no_z:
            z=pd.to_numeric(info.z,errors='coerce').astype(float)
        ok=z.between(.0001,.5).to_numpy()
        blind,known={},{}
        early=None
        with threadpool_limits(limits=1):
            if ok.any() and self.survey=='ZTF':
                m=self.get('early_flat')
                # The early model sees a separately clipped 30-day prefix.
                x=m.design(visits,info.assign(z=z))
                early=np.mean([probs(model,x) for model in m.flats],axis=0)
            for day in ([30,60,90] if early is not None else [90]):
                tables=[]
                for k in keys:
                    v=validate(visits[k],day)
                    tables.append(features(v,self.survey,info.loc[k,['ext0','ext1']].to_numpy(float),
                        z.loc[k],27.5 if self.survey=='ZTF' else 23.9))
                frame=pd.DataFrame(tables,index=keys)
                blind[day],known[day]=[],[]
                for group in (['ATLAS'] if self.survey=='ATLAS' else ['ZTF','original']):
                    models=self.get(f'{group}_{day}')
                    if day==90:
                        blind[day].append(models[0].predict(frame)['blend'])
                    if ok.any():
                        known[day].append(route(models,frame)['blend'])
                    else:
                        known[day]=blind[day]
            p=combine(self.survey,ok,blind,known,early)
        if not np.allclose(p.sum(1),1) or not np.isfinite(p).all():
            raise ArithmeticError('Invalid probabilities')
        return pd.DataFrame(p,columns=CL,index=keys)

    def decide(self,p,power=.5):
        """Optional cost-sensitive class decision using the original training frequencies."""
        prior=self.get(self.survey+'_90')[0].prior
        return (p[CL]/prior**power).idxmax(axis=1)

    def review(self,visits,info,year,no_z=False,budget=10,sparse_slots=0,iib_cost=0.):
        """Batch ranking with optional IIb cost. Annual budget, retrospective batch only."""
        from boundary_cost import utility
        from specialists import boundary
        p=self.predict(visits,info,no_z)
        info=info.loc[p.index]
        n=pd.Series({k:len(validate(visits[k],90)) for k in p.index})
        score=p.Ibc
        if iib_cost:
            risks=[]
            for day in (30,60,90):
                rows=[]
                for k in p.index:
                    r=info.loc[k]
                    z=np.nan if no_z or pd.isna(r.get('z')) else float(r.z)
                    rows.append(features(validate(visits[k],day),self.survey,[r.ext0,r.ext1],z,
                                         27.5 if self.survey=='ZTF' else 23.9))
                f=pd.DataFrame(rows,index=p.index)
                risks.append(boundary(self.get('boundary_'+str(day)),f,not no_z))
            p['iib_risk']=np.mean(risks,axis=0)
            score=utility(score,p.iib_risk,iib_cost)
        p['n_seen']=n
        p['utility']=score
        p['selected']=allocate(score,n,year,budget,sparse_slots)
        return p


if __name__=='__main__':
    with threadpool_limits(limits=1):
        train_legacy()

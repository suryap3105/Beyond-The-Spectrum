"""Additional earlier ZTF photometry and a pooled IIb versus Ibc boundary fit."""
from pivot_model import *
from run_pivot import frame
from common import OA,stats
from joblib import Parallel,delayed


class Boundary:
    def __init__(self,z):
        self.z=z

    def fit(self,x,l):
        # Use only normalized shape and physical quantities for cross-survey transfer.
        q=design(x,self.z)
        q=q.filter(regex='^(salt_|arn_|cool_|plateau_|clock_|shape_)').drop(columns=['salt_x0'])
        b=l.label.eq('SN IIb')
        k=(b|l.family.eq('Ibc'))&(x.known_salt_z.notna() if self.z else True)
        q=q.loc[k]
        self.cols=sorted(q.columns[q.notna().any()])
        self.med=q[self.cols].median()
        self.prior=b[k].mean()
        self.nii=int(b[k].sum())
        self.model=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=4,max_features=.25,
                      random_state=101,n_jobs=1).fit(q[self.cols].fillna(self.med).values,b[k].values)
        return self

    def predict(self,x):
        q=design(x,self.z).reindex(columns=self.cols).fillna(self.med)
        return self.model.predict_proba(q.values)[:,1]


def boundary(pair,x,z):
    ok=x.get('known_salt_z',pd.Series(np.nan,index=x.index)).notna().to_numpy() & z
    q=np.zeros(len(x))
    for m,t in zip(pair,[~ok,ok]):
        if t.any():
            q[t]=m.predict(x[t])
    return q


def fit(day):
    p=pd.read_csv(OA/'results/parents.csv',index_col='parent')
    base=frame(day)
    extra=pd.read_csv(CACHE/'extra.csv',index_col='object_id')
    more=pd.read_parquet(CACHE/f'extra_{day}.parquet')
    tr=p.query("status=='train'")
    te=p.query("status=='later'")
    assert tr.start.max()+90<te.start.min() and extra.start.max()+90<te.start.min()
    assert not extra.parent.isin(p.index).any() and extra.index.equals(more.index)
    x=pd.concat([base.loc[tr.index],more])
    l=pd.concat([tr,extra])
    assert x.index.is_unique and x.index.equals(l.index)
    test=base.loc[te.index]
    views={'base':test}
    if day in [30,60,90]:
        views['thin']=frame(day,'thin').loc[te.index]
    with threadpool_limits(limits=1):
        guard=[Boundary(z).fit(x,l) for z in [False,True]]
        print(day,'boundary IIb counts',[b.nii for b in guard],flush=True)
        joblib.dump(guard,CACHE/f'boundary_{day}.joblib',compress=2)
        results={v:pd.DataFrame(index=t.index) for v,t in views.items()}
        for tag,sel in [('expanded',l.index[l.survey.eq('ZTF')|l.index.isin(extra.index)]),
                        ('original',tr.index[tr.survey.eq('ZTF')])]:
            models=[train([x.loc[sel]],l,z,(19,41,73),'three') for z in (False,True)]
            joblib.dump(models,CACHE/f'{tag}_{day}.joblib',compress=2)
            for v,t in views.items():
                s=results[v]
                for mode,z in [('blind',False),('routed',True)]:
                    r=route(models,t) if z else models[0].predict(t)
                    s[mode+'_boundary']=boundary(guard,t,z)
                    for name in ['blend','flat','et','pair']:
                        a=tag+'_'+mode+'_'+name
                        s[a]=r[name][:,2]
                        if name=='blend':
                            s[a+'_Ia']=r[name][:,0]
                            s[a+'_II']=r[name][:,1]
        for v,d in results.items():
            d.to_parquet(CACHE/f'special_{day}_{v}.parquet')
            d=d.join(te[['survey','label','year','family','n']]).query("survey=='ZTF'")
            if v=='base':
                for a in [k for k in d if k.endswith('_blend')]:
                    k=d.groupby('year')[a].rank(method='max',ascending=False)<=10
                    y=d.family.eq('Ibc').astype(int)
                    print(day,a,round(stats(y,d.year,d[a])['AP'],4),int(y@k),
                          int((k&d.label.eq('SN IIb')).sum()),int(y@(k&d.n.lt(14))),flush=True)


if __name__=='__main__':
    import specialists
    import sys
    Parallel(n_jobs=2)(delayed(specialists.fit)(day) for day in ([int(a) for a in sys.argv[1:]] or [30,90,60]))

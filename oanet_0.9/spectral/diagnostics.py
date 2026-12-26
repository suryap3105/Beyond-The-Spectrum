"""Paired post-hoc diagnostics. No model tuning on later outcomes."""
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold,KFold,cross_val_predict
from statsmodels.stats.multitest import multipletests
from spectral.paired import OUT,TMP,ARMS
from threadpoolctl import threadpool_limits

def interval(v,clusters=None,seed=1910):
    v=np.array(v,float)
    rng=np.random.default_rng(seed)
    if clusters is not None:
        labels,ix=np.unique(clusters,return_inverse=True)
        den=np.bincount(ix)
        sums=np.bincount(ix,v)
    else:
        sums=v
        den=np.ones(len(v))
    draws=[]
    for _ in range(80):
        k=rng.integers(0,len(sums),(100,len(sums)))
        draws.extend(sums[k].sum(1)/den[k].sum(1))
    return [v.mean(),*np.quantile(draws,[.025,.975])]

def matched():
    summary=[];contrasts=[];pert=[];pol=[];takes=[];sub=[];refits=[];tables=[]
    for s in ('ATLAS','ZTF'):
        q=pd.read_parquet(TMP/f'pred_{s}.parquet')
        gains=pd.read_csv(OUT/f'refit_{s}.csv').gain
        refits.append([s,len(gains),*np.quantile(gains,[.025,.5,.975])])
        for dest,pool in q[q.view=='base'].groupby('survey'):
            truth=pool.y.to_numpy()
            for a in ARMS+[a+'_cal' for a in ARMS]:
                score=pool[a].to_numpy()
                x=logit(np.clip(score,.001,.999))[:,None]
                cal=LogisticRegression(C=1e6,tol=1e-8).fit(x,truth)
                summary.append([s,dest,a,len(pool),truth.sum(),score.mean(),np.mean((truth-score)**2),
                         average_precision_score(truth,score),cal.intercept_[0],cal.coef_[0,0]])
                if s==dest:
                    bins=pd.cut(score,[-.01,.025,.05,.10,.20,.40,1.])
                    for k,g in pool.groupby(bins,observed=True):
                        tables.append([s,a,str(k),len(g),int(g.y.sum()),g[a].mean(),g.y.mean()])
            if s!=dest:continue
            for a,b in [('Curve','Dual'),('GBCurve','Dual'),('GBJoint','Dual'),('Shape','Dual'),('Joint','Dual'),
                        ('Observation','Dual'),('Curve_cal','Dual_cal'),('Dual','Dual_cal')]:
                diff=(pool[a]-truth)**2-(pool[b]-truth)**2
                se=diff.std()/np.sqrt(len(diff))
                contrasts.append([s,a,b,*interval(diff),2*norm.sf(abs(diff.mean()/se))])
            for group,g in [('all',pool),('sparse',pool[pool['sparse']]),('failed',pool[pool.failed]),
                            ('both',pool[pool.failed&pool['sparse']]),('one_band',pool[pool.bands==1])]:
                for a,b in [('Curve','Dual'),('Curve_cal','Dual_cal'),('GBJoint','Dual')]:
                    sub.append([s,group,len(g),int(g.y.sum()),a,b,*interval((g[a]-g.y)**2-(g[b]-g.y)**2)])
            for arm in ['Curve','Dual','Dual_cal','GBJoint']:
                raw=pool.set_index('parent')[arm]
                for v,g in q[q.survey==s].groupby('view'):
                    if g[arm].isna().any():continue
                    motion=np.abs(raw.loc[g.parent].to_numpy()-g[arm].to_numpy())
                    pert.append([s,arm,v,len(g),motion.mean(),((g[arm]-g.y)**2).mean(),average_precision_score(g.y,g[arm])])
                # Online simulation. No carry, one slot at the close of each 1/10 of a calendar year.
                r=q[(q.survey==s)&(q.view=='day30')].copy()
                r['ready']=r.start+30
                for year,start in [(2021,59215),(2022,59580),(2023,59945)]:
                    for block in range(10):
                        left=start+block*36.5
                        g=r[(r.ready>=left)&(r.ready<left+36.5)]
                        best=g[g[arm]==g[arm].max()] if len(g) else g
                        take=best.iloc[0] if len(best)==1 else None
                        takes.append([s,arm,year,block+1,left+36.5,len(g),int(g.y.sum()),len(best),
                                      '' if take is None else take.parent,0 if take is None else take.y,
                                      np.nan if take is None else take.ready,np.nan if take is None else take[arm],
                                      '' if take is None else take.label])
    results=pd.DataFrame(contrasts,columns='survey baseline test gain lo hi p'.split())
    results['holm_p']=multipletests(results.p,method='holm')[1]
    results.to_csv(OUT/'paired.csv',index=False)
    print(results[['survey','baseline','test','gain','lo','hi','holm_p']].round(5).to_string(index=False))
    for name,rows,cols in [('scores',summary,'origin destination arm n positives mean brier ap intercept slope'),
          ('reliability',tables,'survey arm bin n positives mean observed'),
          ('subgroups',sub,'survey group n positives baseline test gain lo hi'),
          ('perturbations',pert,'survey arm view n abs_motion brier ap'),
          ('refits',refits,'survey draws lo median hi')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(OUT/(name+'.csv'),index=False)
    t=pd.DataFrame(takes,columns='survey arm year slot deadline_mjd available positives tied_for_first selected hit ready_mjd score label'.split())
    assert (t.ready_mjd.dropna()<t.dropna(subset=['ready_mjd']).deadline_mjd).all()
    assert not t[t.selected!=''].duplicated(['survey','arm','selected']).any()
    t.to_csv(OUT/'chronological.csv',index=False)
    u=t.assign(reviews=t.selected.ne('').astype(int),literal=(t.label=='SN Ib/c').astype(int))
    v=u.groupby(['survey','arm'])[['available','positives','reviews','hit','literal']].sum()
    print(v);v.to_csv(OUT/'budget.csv')

def dependencies():
    d=pd.read_csv('results/predictions.csv')
    out=[];sens=[];bounds=[]
    cases=pd.read_csv('output/all_cases.csv').set_index('parent')
    records=pd.read_csv(OUT/'matches.csv')
    hits=records[(records.primary_z)&(records.setting==0)&records.direction.notna()]
    assert hits.groupby('parent').direction.nunique().max()==1
    lookup=hits.set_index('parent').direction.to_dict()
    for s,q in d[d.panel!='Transfer'].groupby('panel'):
        q=q.set_index('parent')
        a=q.Villar.to_numpy();b=q.OANet.to_numpy();truth=q.y.to_numpy()
        diff=lambda y:(a-y)**2-(b-y)**2
        delta=diff(truth)
        # Coarse sky-cell sensitivity, not actual survey pointings.
        for tag,ix in [('sky10',np.floor(q.ra/10)*100+np.floor((q.dec+90)/10)),
                       ('sky20',(np.floor((q.ra+5)%360/20)*100+np.floor((q.dec+90)/20))),
                       ('quarter',np.floor((q.start-59215)/91.25)),('season',q.year)]:
            out.append([s,tag,ix.nunique(),*interval(delta,ix)])
        conflicts=cases[(cases.survey==s)&(cases.prior_boundary_conflict)&(cases.phase=='later')]
        assert len(conflicts)==(8 if s=='ATLAS' else 7)
        open11=conflicts.index[conflicts.evidence_class=='open']
        use=np.isin(q.index,open11)
        assigned=truth.copy()
        for name in open11:
            if name in lookup:assigned[q.index.get_loc(name)]=int(lookup[name]=='Ibc')
        remain=use&(~np.isin(q.index,list(lookup)))
        for tag,mask,y in [('open_only',use,truth),('all_flags',np.isin(q.index,conflicts.index),truth),
                           ('after_model',remain,assigned)]:
            delta=diff(y)
            alt=diff(1-y)
            low=np.where(mask,np.minimum(delta,alt),delta)
            high=np.where(mask,np.maximum(delta,alt),delta)
            bounds.append([s,tag,int(mask.sum()),int((y!=truth).sum()),delta.mean(),*interval(low),*interval(high)])
        # Sensitivity to unobserved label error. Rates conditional on recorded class, not fitted.
        for miss,false_pos in [(0,0),(.01,.1),(.02,.2),(.05,.3),(.1,.5)]:
            p=np.where(truth==1,1-false_pos,miss)
            d0=diff(0);d1=diff(1)
            expected=d0+(d1-d0)*p
            rng=np.random.default_rng(775)
            means=[]
            for _ in range(80):
                ids=rng.integers(0,len(q),(100,len(q)))
                flips=rng.random(ids.shape)<p[ids]
                means.extend(np.where(flips,d1[ids],d0[ids]).mean(axis=1))
            sens.append([s,miss,false_pos,expected.mean(),*np.quantile(means,[.025,.975])])
    for name,data,fields in [('clusters',out,'survey cluster groups gain lo hi'),
                             ('error_scenarios',sens,'survey control_to_ibc ibc_to_control expected lo hi'),
                             ('bounds',bounds,'survey assumption undecided model_flips central worst worst_lo worst_hi best best_lo best_hi')]:
        pd.DataFrame(data,columns=fields.split()).to_csv(OUT/(name+'.csv'),index=False)

def residual():
    p=pd.read_csv('results/parents.csv').set_index('parent')
    d=pd.read_parquet('data/views.parquet')
    base=d[d.view=='base'].set_index('parent')
    rows=[]
    for s,g in p[p.status.isin(['train','later'])].groupby('survey'):
        x=base.loc[g.index]
        old=(g.status=='train').to_numpy()
        y=(g.family=='Ibc').to_numpy()
        def design(prefix):
            v=x.filter(regex='^'+prefix)
            return np.c_[v.fillna(v[old].median()).fillna(0).to_numpy(),v.isna().to_numpy()]
        obs=design('obs_');morph=design('shape_')
        def reg():return ExtraTreesRegressor(n_estimators=100,min_samples_leaf=12,max_features=.65,random_state=426,n_jobs=1)
        kf=KFold(5,shuffle=True,random_state=51)
        resid=morph.copy()
        resid[old]-=cross_val_predict(reg(),obs[old],morph[old],cv=kf)
        resid[~old]-=reg().fit(obs[old],morph[old]).predict(obs[~old])
        def clf():return ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,random_state=191,n_jobs=1)
        for name,z in [('observing',obs),('shape',morph),('residual',resid)]:
            prob=clf().fit(z[old],y[old]).predict_proba(z[~old])[:,1]
            k=StratifiedKFold(5,shuffle=True,random_state=51)
            t=cross_val_predict(clf(),z,~old,cv=k,method='predict_proba')[:,1]
            rows.append([s,name,roc_auc_score(~old,t),np.mean((prob-y[~old])**2),average_precision_score(y[~old],prob)])
    pd.DataFrame(rows,columns='survey arm period_auc brier ap'.split()).to_csv(OUT/'residualization.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        dependencies()
        residual()
        matched()

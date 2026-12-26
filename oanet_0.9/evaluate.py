"""Resample parents with paired multiplicities and whole tie blocks."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from cohorts import ROOT,RESULT
from models import ALL,SEEDS

DRAWS=4000
K=10

def select(scores,k=K):
    a=np.asarray(scores)
    if len(a)<=k:
        return np.ones(len(a),bool)
    return a>np.sort(a)[-k-1]

def ranked(d,arm,abstain=False):
    use=(d.n>=4)&(d.sd<=.10) if abstain else pd.Series(True,index=d.index)
    chosen=pd.Series(False,index=d.index)
    for _,g in d.loc[use].groupby('year'):
        chosen.loc[g.index]=select(g[arm])
    return use,chosen

def wilson(h,n):
    if not n:
        return np.nan,np.nan
    z=norm.ppf(.975)
    p=h/n
    m=(p+z*z/(2*n))/(1+z*z/n)
    r=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return max(m-r,0),min(m+r,1)

def score(d,arm,abstain=False):
    elig,c=ranked(d,arm,abstain)
    h=int(d.loc[c,'y'].sum())
    n=int(c.sum())
    positives=int(d.y.sum())
    rl,rh=wilson(h,positives)
    pl,ph=wilson(h,n)
    return dict(N=len(d),P=positives,AP=average_precision_score(d.y,d[arm]) if positives else np.nan,
          AUROC=roc_auc_score(d.y,d[arm]) if 0<positives<len(d) else np.nan,
          Brier=np.mean((d.y-d[arm])**2),pred_mean=d[arm].mean(),
          reviews=n,hits=h,missed=positives-h,false_calls=n-h,abstained=int((~elig).sum()),
          abstained_ibc=int(d.loc[~elig,'y'].sum()),recall=h/positives if positives else np.nan,
          rec_lo=rl,rec_hi=rh,precision=h/n if n else np.nan,prec_lo=pl,prec_hi=ph)

def counts(rng,years,b):
    w=np.zeros((b,len(years)),dtype=np.int32)
    for year in np.unique(years):
        ii=np.flatnonzero(years==year)
        idx=rng.integers(0,len(ii),(b,len(ii)))
        w[:,ii]=np.bincount((idx+len(ii)*np.arange(b)[:,None]).ravel(),minlength=b*len(ii)).reshape(idx.shape)
    return w

def order_blocks(s):
    order=np.argsort(-s,kind='stable')
    return order, np.flatnonzero(np.r_[np.diff(s[order])!=0,True])

def ap_batch(y,s,w):
    ix,last=order_blocks(s)
    nn=np.cumsum(w[:,ix],axis=1)[:,last]
    tp=np.cumsum(w[:,ix]*y[ix],axis=1)[:,last]
    inc=np.diff(tp,axis=1,prepend=0)
    return (inc*tp/np.maximum(nn,1)).sum(1)/np.where(tp[:,-1]>0,tp[:,-1],np.nan)

def yield_batch(y,s,years,w):
    h=np.zeros(len(w))
    for yr in np.unique(years):
        idx=np.flatnonzero(years==yr)
        ix,last=order_blocks(s[idx])
        z=idx[ix]
        n=np.cumsum(w[:,z],axis=1)[:,last]
        tp=np.cumsum(w[:,z]*y[z],axis=1)[:,last]
        h+=np.where(n<=K,tp,0).max(axis=1)
    return h

def intervals(d,full=True,base='Villar'):
    rng=np.random.default_rng(901)
    y=d.y.to_numpy()
    yr=d.year.to_numpy()
    arms=(base,'OANet')
    pred={a:d[a].to_numpy() for a in arms}
    v={}
    for i in range(0,DRAWS,100):
        w=counts(rng,yr,100)
        if not i:
            w=np.vstack([np.ones(len(y),dtype=int),w])
        for a,s in pred.items():
            batch={'Brier':(w@((y-s)**2))/len(y),'AP':ap_batch(y,s,w)}
            if full:
                batch.update(hits=yield_batch(y,s,yr,w))
                for mode in ['thin','half']:
                    batch[mode]=(w@np.abs(s-d[a+'_'+mode].to_numpy()))/len(y)
            for m,val in batch.items():
                v.setdefault((m,a),[]).append(val)
    for m in sorted({k[0] for k in v}):
        x,z=(np.concatenate(v[m,a]) for a in arms)
        gain=(z-x) if m in ('AP','hits') else x-z
        for arm,values in [(arms[0],x),('OANet',z),('gain',gain)]:
            vals=values[1:][np.isfinite(values[1:])]
            lo,hi=np.quantile(vals,[.025,.975]) if len(vals)>=2000 else (np.nan,np.nan)
            yield dict(metric=m,arm=arm,value=values[0],lo=lo,hi=hi,valid=len(vals),N=len(y),P=y.sum())

def drift():
    p=pd.read_csv(RESULT/'parents.csv')
    d=pd.read_parquet(ROOT/'data/views.parquet').query("view=='base'").set_index('parent')
    for survey,g in p.groupby('survey'):
        y=(g.status=='later').astype(int)
        for prefix in ('obs_','shape_','level_'):
            model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),
                    ExtraTreesClassifier(n_estimators=160,min_samples_leaf=5,random_state=19,n_jobs=4))
            prob=cross_val_predict(model,d.loc[g.parent,d.columns.str.startswith(prefix)],y,
                    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=901),method='predict_proba')[:,1]
            yield dict(survey=survey,component=prefix,auc=roc_auc_score(y,prob),N=len(y))

def standardize(panel,g,p):
    def keys(d):
        return (np.digitize(d.n,[14,30])*4+2*(d.bands-1)+d.exposed)
    a=keys(p).value_counts(normalize=True)
    b=keys(g).value_counts(normalize=True)
    support=a.index.isin(b.index)
    w=keys(g).map(a.div(b).fillna(0)).to_numpy()
    ess=w.sum()**2/(w@w) if w.sum() else 0
    ok=support.all() and ess>=.5*len(g)
    pd.DataFrame({'early':a,'later':b,'ratio':a/b}).sort_index().to_csv(RESULT/f'cells_{panel}.csv')
    ans=dict(panel=panel,early=len(p),later=len(g),mass=a[support].sum(),ess=ess,valid=ok)
    for arm in ['Villar','OANet']:
        loss=(g[arm]-g.y)**2
        ans[arm]=np.average(loss,weights=w) if ok else np.nan
        ans[arm+'_class_mix']=sum(f*loss[g.family==c].mean() for c,f in p.family.value_counts(normalize=True).items())
    return ans

def diagnostic(g,panel):
    for arm in ['OANet','Villar']:
        for key,group in g.groupby(pd.cut(g[arm],[-1,.05,.10,.20,.35,.50,1]),observed=True):
            h=int(group.y.sum())
            lo,hi=wilson(h,len(group))
            yield dict(panel=panel,arm=arm,bin=str(key),N=len(group),P=h,
                       predicted=group[arm].mean(),observed=h/len(group),lo=lo,hi=hi)

def main():
    p=pd.read_csv(RESULT/'parents.csv')
    raw=pd.read_parquet(ROOT/'data/scores.parquet')
    metrics=[]; ci=[]; stability=[]; cal=[]; std=[]; queue=[]; influence=[]; subtypes=[]
    for panel,data in raw.groupby('panel'):
        g=data[data.view=='base'].set_index('parent').copy()
        for name in ['thin','half']:
            stress=data[data.view==name].set_index('parent')
            for arm in ['Villar','OANet','Villar_units','Boost','Joint','Bright']:
                g[arm+'_'+name]=stress[arm]
                stability.append(dict(panel=panel,arm=arm,stress=name,
                        mean_change=(g[arm]-stress[arm]).abs().mean(),**score(stress,arm)))
        cal.extend(diagnostic(g,panel))
        std.append(standardize(panel,g,p[(p.survey==g.origin.iloc[0])&(p.status=='train')]))
        slices={'all':g,'failed':g[g.failed],'sparse':g[g['sparse']],'both_fit':g[~g.failed],
                'exposed':g[g.exposed==1],'unexposed':g[g.exposed==0]}
        for yr in sorted(g.year.unique()):
            slices[str(yr)]=g[g.year==yr]
            slices['omit'+str(yr)]=g[g.year!=yr]
        for label,d in slices.items():
            if not len(d):
                continue
            arms=ALL+['Boost_units','Villar_units','Bright_units'] if label=='all' else ['Villar','OANet']
            for a in arms:
                metrics.append(dict(panel=panel,group=label,arm=a,**score(d,a)))
            if label in ('all','failed','sparse','unexposed'):
                ci.extend(dict(panel=panel,group=label,**z) for z in intervals(d,label=='all'))
        if panel=='Transfer':
            ci.extend(dict(panel=panel,group='converted',**z) for z in intervals(g,True,'Villar_units'))
        metrics.append(dict(panel=panel,group='abstain',arm='OANet',**score(g,'OANet',True)))
        for arm in ['Villar','OANet']:
            for s in SEEDS:
                metrics.append(dict(panel=panel,group='seed'+str(s),arm=arm,**score(g,arm+'_'+str(s))))
            _,c=ranked(g,arm)
            for subtype,d in g[g.y==1].groupby('label'):
                subtypes.append(dict(panel=panel,arm=arm,label=subtype,N=len(d),hits=int(c[d.index].sum())))
            g['review_'+arm]=c
        loss=(g.Villar-g.y)**2-(g.OANet-g.y)**2
        loo=(loss.sum()-loss)/(len(g)-1)
        influence.append(dict(panel=panel,minimum=loo.min(),maximum=loo.max(),most_influential=(loo-loss.mean()).abs().idxmax()))
        queue.append(g.reset_index()[['panel','parent','year','label','y','n','failed','Villar','OANet','sd','review_Villar','review_OANet']])
    pd.concat(queue).to_csv(RESULT/'decisions.csv',index=False)
    for name,rows in [('metrics',metrics),('intervals',ci),('stress',stability),('period',drift()),
                      ('calibration',cal),('standardized',std),('influence',influence),('subtypes',subtypes)]:
        pd.DataFrame(rows).to_csv(RESULT/f'{name}.csv',index=False)
    print(pd.DataFrame(ci).query("group=='all' and arm=='gain'").to_string(index=False))

if __name__=='__main__':
    main()

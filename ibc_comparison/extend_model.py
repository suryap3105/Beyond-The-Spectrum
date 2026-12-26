"""One earlier parent per split and one total weight per parent across any augmented views."""
from extend_fetch import OUT,HERE
import numpy as np
import pandas as pd
import joblib,sys
from threadpoolctl import threadpool_limits
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import expit,logit,softmax
from lightgbm import LGBMClassifier

OLD=HERE/'early'
LABELS=['Ia','II','IIb','Ibc']
def objects():
    p=pd.read_csv(OUT/'objects.csv',index_col='parent',float_precision='round_trip')
    p['species']=p.family.where(p.label.ne('SN IIb'),'IIb')
    tr=p[p.status.eq('train')]
    later=p[p.status.eq('later')]
    assert p.index.is_unique and tr.start.max()+90<later.start.min()
    assert len(later)==2764 and later.y.sum()==107
    return p,tr,later

def config(tag):
    return ('free' if tag=='free' else 'plain' if tag=='no_flux' else 'fixed')

def columns(x,tag):
    names=x.columns
    if tag=='no_lines':
        names=[n for n in names if not (n.startswith('sed_line') or n.endswith('_flat'))]
    if tag=='no_ia':
        names=[n for n in names if not (n.startswith('ia_') or 'shoulder' in n)]
    if tag=='spectral':names=[n for n in names if n.startswith(('sed_','ia_'))]
    return sorted(names)

class Experts:
    def __init__(self,tag):
        self.tag=tag

    def fit(self,views,p):
        self.names=columns(views[0],self.tag)
        self.blocks={}
        v=np.vstack([q.loc[p.index,self.names].values for q in views])
        y=np.tile(p.species.values,len(views))
        weights=np.repeat([1.] if len(views)==1 else [.6,.2,.2],len(p))
        self.prior=p.species.value_counts(normalize=True).reindex(LABELS).values
        for name in LABELS[:-1]:
            keep=np.isin(y,[name,'Ibc'])
            a,b,w=v[keep],(y[keep]==name).astype(int),weights[keep]
            med=SimpleImputer(strategy='median').fit(a)
            a=med.transform(a)
            norm=QuantileTransformer(n_quantiles=60,output_distribution='normal',random_state=320).fit(a)
            reg=LogisticRegression(C=.035,max_iter=600).fit(norm.transform(a),b,sample_weight=w)
            tree=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=3,max_features=.32,n_jobs=1,random_state=725)
            tree.fit(a,b,sample_weight=w)
            booster=LGBMClassifier(n_estimators=80,learning_rate=.055,max_depth=4,num_leaves=9,
                min_child_samples=12,reg_lambda=2.,colsample_bytree=.62,verbosity=-1,n_jobs=1,random_state=105)
            booster.fit(a,b,sample_weight=w)
            self.blocks[name]=(med,norm,reg,tree,booster)
        return self

    def predict(self,q):
        x=q.loc[:,self.names].values
        out={}
        for j,(name,(med,norm,reg,tree,boost)) in enumerate(self.blocks.items()):
            a=med.transform(x)
            t=logit(np.clip(tree.predict_proba(a)[:,1],.002,.998))
            g=boost.booster_.predict(a,raw_score=True,num_threads=1)
            r=reg.decision_function(norm.transform(a))
            prior=np.log(self.prior[j]/self.prior[-1])
            # Pairwise likelihood-ratio estimates, prior adjusted for the expanded controls.
            out[name]=(.35*r+.35*g+.30*t)-prior
            out[name+'_linear']=r-prior
            out[name+'_trees']=(g+t)/2-prior
        return pd.DataFrame(out,index=q.index)

def score(a,prior):
    h=a.copy()
    for suffix in ['','_linear','_trees']:
        rival=a[[k+suffix for k in LABELS[:-1]]].values
        logratio=rival+np.log(prior[:-1]/prior[-1])[None,:]
        p=softmax(np.c_[logratio,np.zeros(len(a))],axis=1)
        h['p'+suffix]=p[:,-1]
        h['cost'+suffix]=np.exp(-np.max(rival+.5*np.log(prior[:-1]/prior[-1]),axis=1))
    return h

def calibrate(o,p):
    # Pre-existing out-of-fold support is measured on the original training cohort only.
    prev=pd.read_csv(OLD/'fixed_both_oof.csv',index_col='parent')
    core=p.loc[prev.index]
    prior=core.family.value_counts(normalize=True).reindex(['Ia','II','Ibc']).values
    w=prev[['Ia','II','Ibc']].values/np.sqrt(prior)
    support=pd.Series(w[:,2]/w[:,:2].max(axis=1),index=prev.index).reindex(o.index)
    pos=p.species.eq('Ibc')
    subsets={'all':pos,'core':pos&support.notna(),'loose':pos&(support>=.1),'high':pos&(support>=1.)}
    choices={}
    for group,m in subsets.items():
        choices[group]=o.loc[m].max()
    # Fixed tail cutoffs measure approximate two and five percent earlier positive losses.
    for level in [.95,.98]:
        choices[str(level)]=o[pos].quantile(level)
    return pd.DataFrame(choices)

def train(tag):
    p,tr,later=objects()
    if tag=='old_pool':tr=tr[tr.source.ne('BTS additional')]
    names=['base'] if tag=='no_aug' else ['base','gap','sparse']
    views=[pd.read_parquet(OUT/f'physical_{name}_{config(tag)}.parquet') for name in names]
    core=tr[tr.source.eq('core')]
    prior=core.species.value_counts(normalize=True).reindex(LABELS).values
    oof=[]
    for i,j in StratifiedKFold(n_splits=5,shuffle=True,random_state=817).split(tr,tr.species):
        f=tr.iloc[i];v=tr.iloc[j]
        assert f.index.intersection(v.index).empty
        model=Experts(tag).fit(views,f)
        oof.append(model.predict(views[0].loc[v.index]))
    o=pd.concat(oof).loc[tr.index]
    cuts=calibrate(o,tr)
    m=Experts(tag).fit(views,tr)
    joblib.dump((m,cuts,prior),OUT/(tag+'.joblib'),compress=1)
    score(o,prior).to_parquet(OUT/(tag+'_oof.parquet'))
    s=score(m.predict(views[0].loc[later.index]),prior)
    s.to_parquet(OUT/(tag+'_test.parquet'))
    results=[]
    for k in LABELS[:-1]:
        for group,subset in [('all',later.n.gt(0)),('sparse',later.n.lt(14)),('dense',later.n.ge(14))]:
            ids=later.index[later.species.isin([k,'Ibc'])&subset]
            b=later.loc[ids].species.eq(k)
            results.append(dict(arm=tag,group=group,task=k,n=len(ids),positive=sum(b),
               auc=roc_auc_score(b,s.loc[ids,k]),ap=average_precision_score(b,s.loc[ids,k])))
    b=later.y
    results.append(dict(arm=tag,group='all',task='Ibc',n=len(s),positive=sum(b),auc=roc_auc_score(b,s.p),
                        ap=average_precision_score(b,s.p),brier=np.mean((b-s.p)**2)))
    df=pd.DataFrame(results)
    df.to_csv(OUT/(tag+'_scores.csv'),index=False)
    print(tag,len(tr),len(m.names),df[df.group.eq('all')][['task','auc','ap']].round(4).values.tolist(),flush=True)

ARMS=['fixed','free','no_flux','no_lines','no_ia','old_pool','no_aug','spectral']
if __name__=='__main__':
    import extend_model
    with threadpool_limits(limits=1):
        for name in sys.argv[1:] or ARMS:extend_model.train(name)


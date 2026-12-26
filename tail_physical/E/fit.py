"""Development only. No score archive, calibration labels or outer outcomes."""
from common import *
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier,LGBMRanker
from threadpoolctl import threadpool_limits
RECIPES=['P0prime','P1','P2']
def learn(x,y,recipe,seed,P):
    assert x.index.equals(y.index) and len(x)>0
    y=y.to_numpy(dtype=int)
    label=(y==1).astype(int)
    assert len(np.unique(label))==2
    kind=P['candidates']['P0']['proxy']
    med=SimpleImputer(strategy='median')
    X=med.fit_transform(x)
    args={k:v for k,v in kind['boost'].items() if k!='weight'}
    args.update(n_jobs=2,random_state=seed,verbosity=-1)
    out=dict(cols=list(x.columns),med=med,recipe=recipe,seed=seed)
    if recipe=='P2':
        rank=LGBMRanker(**args,objective='lambdarank',label_gain=[0,1],lambdarank_truncation_level=10,
                         lambdarank_norm=True,metric='ndcg')
        rank.fit(X,label,group=[len(y)],eval_at=[10])
        out.update(rank=rank)
        return out
    assert recipe in ['P0prime','P1']
    mult=np.where(label==1,2.,1.) if recipe=='P1' else np.ones(len(y))
    weights=len(y)/(5*np.bincount(y,minlength=5)[y])
    tree=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features=.35,random_state=seed,n_jobs=2)
    tree.fit(X,y,sample_weight=weights*mult)
    boost=LGBMClassifier(**args)
    boost.fit(X,label,sample_weight=mult*np.where(label==1,1.,label.sum()/sum(label==0)))
    linear=make_pipeline(StandardScaler(),LogisticRegression(C=.04,max_iter=900,class_weight='balanced'))
    if recipe=='P1':linear.fit(X,label,logisticregression__sample_weight=mult)
    else:linear.fit(X,label)
    out.update(tree=tree,boost=boost,linear=linear)
    return out
def margin(model,x):
    assert list(x.columns)==model['cols']
    X=model['med'].transform(x)
    if model['recipe']=='P2':
        v=model['rank'].booster_.predict(X,raw_score=True,num_threads=1)
    else:
        a=model['tree']
        pr=np.zeros((len(X),5))
        pr[:,a.classes_]=a.predict_proba(X)
        et=np.log((pr[:,1]+.005)/(pr[:,[0,2,3,4]].max(axis=1)+.005))
        g=model['boost'].booster_.predict(X,raw_score=True,num_threads=1)
        v=.45*et+.35*g+.20*model['linear'].decision_function(X)
    assert np.isfinite(v).all()
    return v
def counts(y):
    return dict(n=len(y),Ibc=int(y.eq(1).sum()),controls=int(y.ne(1).sum()))
def main():
    c,p=require('plan')
    a=parents().query('stage=="development"')
    assert len(a)==924 and set(a.role)==set(p['population']['training_roles'])
    y=pd.concat([role_labels(a.index[a.role.eq(role)],role) for role in p['population']['training_roles']]).loc[a.index]
    assert len(y)==924 and set(y)==set(range(5))
    f=fits(a.index)
    x,sup=xpart(f,'free')
    folds=[]
    rows=[]
    out=[]
    inv=pd.read_csv(R/'F/corrected/eligible_folds.csv')
    for i,(lo,hi) in enumerate(p['selection']['folds_half_open']):
        train=a.start.add(90).lt(mjd(lo))
        val=a.start.ge(mjd(lo)) & a.start.lt(mjd(hi)) & a.survey.eq('ZTF')
        assert (int(train.sum()),int(val.sum()))==(inv.training.iloc[i],inv.validation.iloc[i])
        tr=a.index[train&sup]
        va=a.index[val&sup]
        assert len(tr.intersection(va))==0 and y.loc[tr].eq(1).nunique()==2 and y.loc[va].eq(1).nunique()==2
        for role,mask,idx in [('train',train,tr),('validation_ZTF',val,va)]:
            rows.append(dict(fold=i+1,role=role,start=lo,exclusive_end=hi,frame=int(mask.sum()),**counts(y.loc[idx])))
        folds.append((tr,va))
    dest=begin('fit')
    table(dest/'folds.csv',rows)
    cv=[]
    for i,(tr,va) in enumerate(folds):
        temp=pd.DataFrame(dict(manifest_row=a.loc[va,'manifest_row'],fold=i+1,y=y.loc[va].eq(1).astype(int)))
        for recipe in RECIPES:
            model=learn(x.loc[tr],y.loc[tr],recipe,c['seed'],p)
            temp[recipe]=margin(model,x.loc[va])
            cv.append(dict(fold=i+1,recipe=recipe,pauc=roc_auc_score(temp.y,temp[recipe],max_fpr=.01)))
        out.append(temp)
    oof=pd.concat(out)
    assert oof.index.is_unique and len(folds)==3
    ctab=pd.DataFrame(cv)
    means=ctab.groupby('recipe').pauc.mean().to_dict()
    chosen=next(k for k in RECIPES if max(means.values())-means[k]<=1e-12)
    table(dest/'fold_performance.csv',ctab)
    table(dest/'out_of_fold.csv',oof)
    write(dest/'selection.json',dict(selected_for_diagnostics=chosen,mean_standardized_pauc=means))
    mapping={k:LogisticRegression(C=1.,max_iter=1000,solver='lbfgs').fit(oof[[k]].to_numpy(),oof.y) for k in RECIPES}
    joblib.dump(mapping,dest/'probability_maps.joblib',compress=3)
    manifest=[]
    for arm in ['free','known']:
        x,sup=xpart(f,arm)
        ids=a.index[sup]
        assert set(y.loc[ids])==set(range(5))
        table(dest/(arm+'_training.csv'),a.loc[ids,['manifest_row','year','survey','pipeline']])
        runs=[(r,c['seed']) for r in RECIPES]
        if arm=='free':runs+=[(chosen,seed) for seed in c['secondary_seeds']]
        for recipe,seed in runs:
            model=learn(x.loc[ids],y.loc[ids],recipe,seed,p)
            name=(recipe if arm=='free' else 'A_'+recipe)+(f'_{seed}' if seed!=c['seed'] else '')
            fn=name+'.joblib'
            joblib.dump(model,dest/fn,compress=3)
            manifest.append(dict(name=name,recipe=recipe,arm=arm,seed=seed,file=fn,
                 training_sha=sha(dest/(arm+'_training.csv')),predictors=len(x.columns),**counts(y.loc[ids])))
    table(dest/'models.csv',manifest)
    table(dest/'development_by_source.csv',a.assign(Ibc=y.eq(1),free=f.free_status.eq('fit'),known=f.known_status.eq('fit')).groupby(
          ['survey','year','pipeline']).agg(n=('Ibc','size'),ibc=('Ibc','sum'),blind_supported=('free','sum'),assisted_supported=('known','sum')).reset_index())
    seal(dest,selected=chosen,frame=counts(y),oof=counts(oof.y),folds=3,models=len(manifest))
    print(pd.DataFrame(rows).to_string(index=False))
    print(counts(y),means,chosen,manifest[0]['n'],manifest[3]['n'])
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

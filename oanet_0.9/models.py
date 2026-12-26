"""Locked forest comparison. No probability calibration on later data."""
import numpy as np
import pandas as pd
from joblib import Parallel,delayed
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from cohorts import ROOT,RESULT

SEEDS=(19,41,73,101,137)
VIEWS=('base','thin','half')
ARM={'Villar':('v_',),'Boost':('v_',),'Observe':('obs_',),'Shape':('shape_',),
     'Joint':('obs_','shape_'),'Bright':('obs_','shape_','level_'),
     'AugJoint':('obs_','shape_'),'AugShape':('shape_',)}
ALL=['Prior',*ARM,'OANet']

def matrices():
    p=pd.read_csv(RESULT/'parents.csv').set_index('parent')
    d=pd.read_parquet(ROOT/'data/views.parquet')
    full=pd.read_csv(RESULT/'fits_base.csv',index_col='parent').reindex(p.index)
    cut=pd.read_csv(RESULT/'fits_thin.csv',index_col='parent')
    p['failed']=(full.blue_status!='ok')|(full.red_status!='ok')
    p['sparse']=p.n<14
    p['y']=(p.family=='Ibc').astype(int)
    assert full.blue_status.notna().all()
    assert set(cut.index)==set(p.index[p.status=='later'])
    def extract(f):
        return f.drop(columns=['blue_status','red_status']).add_prefix('v_')
    base=extract(full)
    half=base.loc[p.status=='later'].copy()
    for c in half:
        if c.endswith(('amplitude','beta','peak_flux')):
            half[c]*=.5
    f=pd.concat([base.assign(view='base'),extract(cut).assign(view='thin'),half.assign(view='half')])
    return p,d.merge(f.reset_index(),how='left',on=['parent','view'],validate='1:1')

def encode(train,test):
    # Use only columns supported by the training data.
    train=train.loc[:,train.notna().any()]
    test=test[train.columns]
    med=train.median()
    def fill(v):
        return np.column_stack([v.fillna(med).to_numpy(),v.isna().to_numpy()]).astype('float32')
    return fill(train),fill(test)

def fit_arm(arm,seed,x,y,t):
    if arm=='Boost':
        model=LGBMClassifier(n_estimators=100,num_leaves=7,learning_rate=.04,min_child_samples=12,
                             n_jobs=1,random_state=seed,verbosity=-1,deterministic=True,force_col_wise=True)
    else:
        model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=15 if arm.startswith('Aug') else 3,
                                   max_features='sqrt',n_jobs=1,random_state=seed)
    model.fit(x,y)
    prob=model.predict_proba(t)
    return prob[:,list(model.classes_).index('Ibc')]

def predict(p,d,survey,*,target=None):
    train_ids=p.index[(p.status=='train')&(p.survey==survey)]
    later_ids=p.index[(p.status=='later')&((p.survey==survey)|(survey=='ATLAS'))]
    test=(d[d.parent.isin(later_ids)] if target is None else target).copy()
    training=d[d.parent.isin(train_ids)]
    assert not test.parent.isin(train_ids).any() and len(training)==5*len(train_ids)
    if target is None:
        assert len(test)==3*len(later_ids)
    outputs=test[['parent','view']].copy()
    outputs['origin']=survey
    outputs['Prior']=p.loc[train_ids,'y'].mean()
    convert=(p.loc[test.parent,'survey'].to_numpy()!=survey)
    test_converted=test.copy()
    for c in test:
        if c.startswith('level_') or (c.startswith('v_') and c.endswith(('peak_flux','beta','amplitude'))):
            test_converted.loc[convert,c]*=3631.e6*10**(-.4*27.5)
    for arm,prefix in ARM.items():
        data=training if arm.startswith('Aug') else training[training.view=='base']
        features=[c for c in data if c.startswith(prefix)]
        needs_units=arm in ('Villar','Boost','Bright') and convert.any()
        compare=pd.concat([test,test_converted]) if needs_units else test
        x,t=encode(data[features],compare[features])
        y=p.loc[data.parent,'family'].to_numpy()
        probs=Parallel(n_jobs=5)(delayed(fit_arm)(arm,s,x,y,t) for s in SEEDS)
        for s,prob in zip(SEEDS,probs):
            outputs[f'{arm}_{s}']=prob[:len(test)]
        outputs[arm]=np.mean(probs,axis=0)[:len(test)]
        if arm in ('Villar','Boost','Bright'):
            outputs[arm+'_units']=np.mean(probs,axis=0)[-len(test):]
    for s in SEEDS:
        outputs[f'OANet_{s}']=(outputs[f'AugJoint_{s}']+outputs[f'AugShape_{s}'])/2
    outputs['OANet']=(outputs.AugJoint+outputs.AugShape)/2
    outputs['sd']=outputs[[f'OANet_{s}' for s in SEEDS]].std(axis=1)
    return outputs

def main():
    p,d=matrices()
    preds=pd.concat([predict(p,d,survey) for survey in ('ATLAS','ZTF')])
    out=preds.merge(p.reset_index(),on='parent',validate='m:1')
    assert out[ALL].notna().all().all() and out.status.eq('later').all()
    assert not out.duplicated(['origin','parent','view']).any()
    out['panel']=np.where(out.origin==out.survey,out.origin,'Transfer')
    out.to_parquet(ROOT/'data/scores.parquet',index=False)
    out[out.view=='base'].to_csv(RESULT/'predictions.csv',index=False)
    print(out.groupby(['panel','view']).size())
if __name__=='__main__':
    main()

"""Faithful local attributions and controlled input perturbations for frozen OANet."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed, parallel_config
from models import matrices, encode, SEEDS, ARM
from features import shape
from fits import inputs

CACHE = Path('tmp/explain')
OUT = Path('output/explain')
GROUPS = ['colour','profile','timing','slopes','coverage','precision','missing']

def group(key):
    if key.startswith('missing_'):
        return 'missing'
    if key.startswith('obs_'):
        return 'precision' if re.search('unc|err|snr',key) else 'coverage'
    if 'colour' in key or 'change' in key:
        return 'colour'
    if re.search('lag|time|width',key):
        return 'timing'
    if re.search('rise|early|late|slope',key):
        return 'slopes'
    return 'profile'

def trajectory(model,x):
    """The parent of every visited non-root node owns that edge's change."""
    j = list(model.classes_).index('Ibc')
    values = np.zeros(x.shape,dtype=float)
    root = 0.
    for estimator in model.estimators_:
        tree = estimator.tree_
        val = tree.value[:,0,j] / tree.value[:,0,:].sum(axis=1)
        root += val[0]
        ancestor = np.zeros(tree.node_count,dtype=int)
        nodes = np.flatnonzero(tree.children_left>=0)
        ancestor[tree.children_left[nodes]] = nodes
        ancestor[tree.children_right[nodes]] = nodes
        rows,child = estimator.decision_path(x).nonzero()
        keep = child!=0
        child = child[keep]
        par = ancestor[child]
        np.add.at(values,(rows[keep],tree.feature[par]),val[child]-val[par])
    k = len(model.estimators_)
    pred = model.predict_proba(x)[:,j]
    np.testing.assert_allclose((root+values.sum(axis=1))/k,pred,atol=1e-12,rtol=0)
    return root/k,values/k

def forest(seed,x,y):
    return ExtraTreesClassifier(n_estimators=160,min_samples_leaf=15,
        max_features='sqrt',random_state=int(seed),n_jobs=1).fit(x,y)

def run_arm(train,test,ids,truth,arm,seed,n):
    cols = [k for k in train if k.startswith(ARM[arm]) and train[k].notna().any()]
    x,t = encode(train[cols],test[cols])
    model = forest(seed,x,truth.loc[train.parent])
    pred = model.predict_proba(t)[:,list(model.classes_).index('Ibc')]
    root,d = trajectory(model,t[:n])
    names = cols+['missing_'+c for c in cols]
    # Exclude every view of a validation parent from its teacher model.
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=814)
    oof = np.full(len(ids),np.nan)
    base = train.loc[train.view.eq('base')].set_index('parent').loc[ids]
    for it,iv in cv.split(ids,truth.loc[ids]):
        a = train.loc[train.parent.isin(ids[it])]
        assert not a.parent.isin(ids[iv]).any()
        x,t = encode(a[cols],base.iloc[iv][cols])
        m = forest(seed,x,truth.loc[a.parent])
        oof[iv] = m.predict_proba(t)[:,list(m.classes_).index('Ibc')]
    assert np.isfinite(oof).all()
    return pred,root,pd.DataFrame(d,columns=names),oof

def alternatives(objects,light):
    rows = []
    for name in objects:
        x = light[name]
        for tag,mask in [('day30',x[:,0]<=x[0,0]+30),('red_only',x[:,1]==1),
                         ('depth',x[:,2]>=8*x[:,3]),('blackout',np.floor(x[:,0])%21>=7)]:
            mask[0] = True
            rows.append(dict(parent=name,view=tag,**shape(x[mask])))
    return pd.DataFrame(rows)

def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    p,v = matrices()
    _,light = inputs()
    locked = pd.read_parquet('data/scores.parquet')
    locked = locked[locked.panel!='Transfer'].set_index(['parent','view'])
    out,trainrows,features = [],[],[]
    for survey in ['ATLAS','ZTF']:
        ids = p.index[(p.survey==survey)&(p.status=='train')]
        later = p.index[(p.survey==survey)&(p.status=='later')]
        n = len(later)
        a = v[v.parent.isin(ids)]
        base = v[v.parent.isin(later)&(v.view!='half')]
        views = ['base','thin','day30','red_only','depth','blackout']
        test = pd.concat([base,alternatives(later,light)],ignore_index=True)
        order = pd.MultiIndex.from_product([views,later],names=['view','parent'])
        test = test.set_index(['view','parent']).loc[order].reset_index()
        keys = [(arm,s) for arm in ['AugJoint','AugShape'] for s in SEEDS]
        print('Reconstructing',survey,len(ids),n,flush=True)
        with parallel_config(backend='loky',inner_max_num_threads=1):
            runs = Parallel(n_jobs=4,verbose=5)(delayed(run_arm)(a,test,ids,p.family,arm,s,n) for arm,s in keys)
        frame = pd.DataFrame(index=later)
        contributions = pd.DataFrame(index=np.arange(n))
        grouped = []
        for (arm,s),(pred,root,delta,oof) in zip(keys,runs):
            for j,mode in enumerate(views[:2]):
                expected = locked.xs(mode,level='view').loc[later,f'{arm}_{s}']
                np.testing.assert_allclose(pred[j*n:(j+1)*n],expected,atol=1e-12,rtol=0)
            contributions = contributions.add(delta/len(keys),fill_value=0)
            grouped.append(delta.T.groupby(group).sum().T.reindex(columns=GROUPS,fill_value=0).values)
        raw = np.mean([r[0] for r in runs],axis=0)
        for j,mode in enumerate(views):
            frame['p_'+mode] = raw[j*n:(j+1)*n]
            frame['n_'+mode] = test.obs_n.to_numpy()[j*n:(j+1)*n].astype(int)
        frame['root'] = np.mean([r[1] for r in runs])
        byseed = (np.array(grouped[:5])+np.array(grouped[5:]))/2
        for j,k in enumerate(GROUPS):
            frame['path_'+k] = byseed[:,:,j].mean(0)
            frame['signs_'+k] = (np.sign(byseed[:,:,j])==np.sign(frame['path_'+k].to_numpy())).sum(0)
        np.testing.assert_allclose(frame.root+contributions.sum(axis=1).values,frame.p_base,rtol=0,atol=1e-12)
        contributions.index = later
        features.append(contributions)
        frame['positive_feature'] = contributions.idxmax(axis=1).where(contributions.max(axis=1)>0,'')
        frame['negative_feature'] = contributions.idxmin(axis=1).where(contributions.min(axis=1)<0,'')
        frame['positive_change'] = contributions.max(axis=1).clip(lower=0)
        frame['negative_change'] = contributions.min(axis=1).clip(upper=0)
        out.append(frame)
        trainrows.append(pd.DataFrame(dict(survey=survey,teacher=np.mean([r[3] for r in runs],axis=0)),index=ids))
        print('Matched all 10 forests including deletion replay',survey,flush=True)
    pd.concat(out).to_csv(OUT/'paths.csv',index_label='parent')
    pd.concat(features).fillna(0).sort_index(axis=1).to_csv(OUT/'features.csv',index_label='parent',float_format='%.12g')
    pd.concat(trainrows).to_csv(OUT/'teachers.csv',index_label='parent')

if __name__=='__main__':
    main()

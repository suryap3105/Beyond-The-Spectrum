"""Competing-class rejection. Calibrate severity on earlier cross-fitted Ibc examples."""
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from precision_pair import paired_input
from early_fetch import ROOT
from precision_data import bank,DEST
from precision_metrics import cohort,cost_ratio

def features(x,sed,host,aux):
    u=paired_input(x,True).rename(columns=lambda k:k.removeprefix('free_'))
    # Form the same summary for missing bands and singleton batches.
    req=['mag0','mag1','shape_0_time','shape_1_time','shape_colour2','shape_colour5']
    req += [f'shape_{i}_{j}' for i in [0,1] for j in [2,4,6]]
    u=u.reindex(columns=u.columns.union(req,sort=False))
    z=u.salt_z
    dm=25+5*np.log10(4282.75*z*(1+.775*z))
    h=host.reindex(index=x.index,columns=['gr','ri','brightness','w12','w23','rw','sep_norm','r'])
    a=pd.DataFrame(dict(standard=u.salt_standard,standard_distance=abs(u.salt_standard+19.3),
        stretch=u.salt_x1,colour=u.salt_colour,salt_resid=u.salt_mae,salt_loss=u.salt_loss,
        salt_arn=u.salt_arn_logratio,salt_plateau=u.salt_plateau_logratio,
        plateau_arn=u.arn_plateau_logratio,plateau_decline=u.plateau_fade,plateau_mass=u.plateau_mass,
        velocity=u.arn_v,nickel=u.arn_mni,diffusion=u.arn_td,gain=u.cool_gain,
        blue_lag=u.shape_0_time-u.shape_1_time,peak=u.peakmag-dm,
        rg=u.mag0-u.mag1,evolution=u.shape_colour5-u.shape_colour2,
        host_absolute=h.r-dm,contrast=h.r-u.peakmag),index=x.index)
    for band in [0,1]:
        for i,j in [(2,4),(4,6),(2,6)]:
            a[f'd{band}_{i}_{j}']=u[f'shape_{band}_{j}']/u[f'shape_{band}_{i}']
    s=sed.filter(regex='^sed_.*_loss$')
    b=aux.filter(regex='^bound_.*_.*$')
    return pd.concat([a,h,s,b],axis=1).replace([np.inf,-np.inf],np.nan)

class Rejector:
    def fit(self,x,species):
        self.cols=sorted(x.columns[x.notna().any()])
        X=x[self.cols].values
        self.models={}
        for j,kind in enumerate(['Ia','II']):
            use=species.ne('Ia').values if j else np.ones(len(x),bool)
            y=species.eq(kind).values[use]
            # A core-collapse comparison increases the control set for Ia.
            lin=make_pipeline(SimpleImputer(strategy='median'),QuantileTransformer(n_quantiles=48,
                output_distribution='normal',random_state=914),LogisticRegression(C=.04,max_iter=800))
            tree=make_pipeline(SimpleImputer(strategy='median'),ExtraTreesClassifier(n_estimators=240,
                min_samples_leaf=4,max_features=.4,n_jobs=1,random_state=892))
            self.models[kind]=[m.fit(X[use],y) for m in [lin,tree]]
        return self

    def predict(self,x):
        X=x.reindex(columns=self.cols).values
        return pd.DataFrame({k:np.mean([logit(m.predict_proba(X)[:,1].clip(.001,.999))
            for m in models],axis=0) for k,models in self.models.items()},index=x.index)

def run(block='both'):
    if block not in ('both','limits','host','shape'):
        raise ValueError(block)
    stem='competing' if block=='both' else 'competing_'+block
    p=cohort()
    tr=p[p.status=='train']
    te=p[p.status=='later']
    assert tr.start.max()+90<te.start.min() and tr.index.intersection(te.index).empty
    matrix=features(bank(p.index),pd.read_parquet(DEST/'sed_base.parquet').loc[p.index],
        pd.read_parquet(ROOT/'host.parquet'),pd.read_parquet(ROOT/'early_fixed.parquet').loc[p.index])
    if block in ('shape','limits'):
        matrix=matrix.drop(columns=['gr','ri','brightness','w12','w23','rw','sep_norm','r','host_absolute','contrast'])
    if block in ('shape','host'):
        matrix=matrix.drop(columns=matrix.filter(regex='^bound_').columns)
    outputs=[]
    for fit,val in StratifiedKFold(5,shuffle=True,random_state=756).split(tr,tr.family):
        part=tr.iloc[fit]
        model=Rejector().fit(matrix.loc[part.index],part.family)
        outputs.append(model.predict(matrix.loc[tr.iloc[val].index]))
    q=pd.concat(outputs).loc[tr.index]
    assert q.index.is_unique and np.isfinite(q.values).all()
    q.to_csv(ROOT/(stem+'_oof.csv'))
    prior=tr.family.value_counts(normalize=True).reindex(['Ia','II','Ibc']).values
    # Measure false rejection under progressively narrower earlier candidate pools.
    oof=pd.read_csv(ROOT/f'fixed_{block}_oof.csv',index_col='parent').loc[tr.index]
    support=cost_ratio(oof.values,prior)
    cuts={}
    for name,level in [('all',0.),('loose',.1),('cost',1.)]:
        keep=(support>=level)&tr.family.eq('Ibc')
        cuts[name]=q[keep].max()
        print(name,int(keep.sum()),cuts[name].to_dict(),flush=True)
    model=Rejector().fit(matrix.loc[tr.index],tr.family)
    cuts=pd.DataFrame(cuts)
    joblib.dump((model,cuts),ROOT/(stem+'.joblib'),compress=1)
    preds=model.predict(matrix.loc[te.index])
    preds.to_parquet(ROOT/(stem+'.parquet'))
    return preds,cuts

if __name__=='__main__':
    import early_reject
    with threadpool_limits(limits=1):
        early_reject.run()


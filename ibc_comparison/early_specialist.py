"""Fit Ibc versus IIb on earlier events only, keeping surveys and labels auditable."""
from early_sources import *
from precision_pair import paired_input
from precision_data import bank
from fit_bank import features
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits

def design(x,fixed):
    t=paired_input(x,fixed)
    t=t.rename(columns=lambda k:k.removeprefix('free_'))
    needed=['shape_1_4','shape_1_2','shape_0_4','shape_0_2','shape_0_time','shape_1_time','mag0','mag1']
    t=t.reindex(columns=t.columns.union(needed,sort=False))
    # Use the same columns for both surveys. No redshift, source, count or archive identifiers.
    z=t.filter(regex='^(shape_|cool_|arn_|clock_|salt_(x1|colour|loss|mae|epoch)|plateau_(loss|mae|fade|epoch))')
    z=z.drop(columns=z.filter(regex='(z$|raw|pinned|count|_n$|x0|snr|^shape_.*time)').columns)
    add={'contrast':t.arn_loss-t.cool_loss,'excess':t.arn_first-t.cool_first,
         'delta_epoch':t.cool_epoch-t.arn_epoch,'gain_sign':np.sign(t.cool_gain),
         'lshock_ratio':np.log10(t.cool_lshock/t.cool_mni),
         'decline':np.log(t.shape_1_4/t.shape_1_2),'g_decline':np.log(t.shape_0_4/t.shape_0_2),
         'phase_gap':t.shape_0_time-t.shape_1_time,'peak_color':t.mag0-t.mag1}
    z=pd.concat([z,pd.DataFrame(add,index=x.index)],axis=1).replace([np.inf,-np.inf],np.nan)
    return z

class Specialist:
    def fit(self,x,b,wt):
        self.cols=sorted(x.columns[x.notna().sum()>=4])
        d=x[self.cols].values
        self.prior=float(np.average(b,weights=wt))
        self.et=make_pipeline(SimpleImputer(strategy='median'),ExtraTreesClassifier(
            n_estimators=420,min_samples_leaf=3,max_features=.23,n_jobs=1,random_state=802))
        self.logit=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                                 LogisticRegression(C=.025,max_iter=750))
        self.et.fit(d,b,extratreesclassifier__sample_weight=wt)
        self.logit.fit(d,b,logisticregression__sample_weight=wt)
        return self
    def predict(self,x):
        d=x.reindex(columns=self.cols).values
        a=self.et.predict_proba(d)[:,1]
        b=self.logit.predict_proba(d)[:,1]
        return (a+b)*.5

def run():
    p=pd.read_csv(ROOT/'objects.csv',index_col='parent',float_precision='round_trip')
    curves=joblib.load(ROOT/'detections.joblib')
    extra=p[p.source.str.startswith('ZTF ')]
    a=pd.DataFrame([features(curves[k],'ZTF',[r.ext0,r.ext1],r.catalog,27.5) for k,r in extra.iterrows()],index=extra.index)
    a.to_parquet(ROOT/'special_extra.parquet')
    core=p[p.source=='core']
    at=p[p.source=='ATLAS']
    t=pd.read_parquet(CACHE/'90_base.parquet').loc[at.index]
    x=pd.concat([bank(core.index),a,t]).loc[p.index]
    assert x.index.is_unique and p.index.equals(x.index)
    tr=p[(p.status=='train')&((p.label=='SN IIb')|(p.family=='Ibc'))]
    te=p[p.status=='later']
    assert tr.start.max()+90<te.start.min()
    # The same event groups are removed for both the assisted and blind runs.
    cohort_sources={'original':['core','ZTF extra'],'expanded':['core','ZTF extra','ZTF additional'],
                    'transfer':['core','ZTF extra','ZTF additional','ATLAS']}
    scores=pd.DataFrame(index=te.index)
    rows=[]
    for mode in ['free','fixed']:
        mat=design(x,mode=='fixed')
        for trial,sources in cohort_sources.items():
            sub=tr[tr.source.isin(sources)]
            # Reduce influence of ATLAS because its two passbands differ from ZTF.
            weights=np.where(sub.source.eq('ATLAS'),.5,1.)
            b=sub.label.eq('SN IIb').astype(int).values
            model=Specialist().fit(mat.loc[sub.index],b,weights)
            name=mode+'_'+trial
            joblib.dump(model,ROOT/(name+'.joblib'),compress=2)
            score=pd.Series(model.predict(mat.loc[te.index]),index=te.index)
            scores[name]=score
            for label,m in [('all',te.n.gt(0)),('sparse',te.n.lt(14)),('dense',te.n.ge(14))]:
                use=m&(te.label.eq('SN IIb')|te.family.eq('Ibc'))
                target=te.loc[use,'label'].eq('SN IIb')
                rows.append(dict(name=name,group=label,N=use.sum(),ntrain=len(b),train_iib=b.sum(),prior=model.prior,
                    AUC=roc_auc_score(target,score[use]),AP=average_precision_score(target,score[use])))
    scores.to_parquet(ROOT/'risks.parquet')
    r=pd.DataFrame(rows)
    r.to_csv(ROOT/'specialist.csv',index=False)
    print(r.query("group=='all'").round(4).to_string(index=False))

if __name__=='__main__':
    import early_specialist
    with threadpool_limits(limits=1):
        early_specialist.run()

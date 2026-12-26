"""Re-estimate classifiers on fit-only parent subsets using untrained physical fit features."""
from data import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

def support(a,r,h):
    v=prefix(a,h)
    t,b,f,e=v.T
    f=f*10**(.4*(23.90006562228-r.zp+np.array([r.ext0,r.ext1])[b.astype(int)]))
    out={'n':len(t),'span':np.ptp(t),'bands':len(np.unique(b)),'peak':23.9000656-2.5*np.log10(f.max()),
         'cadence':np.median(np.diff(t)) if len(t)>1 else np.nan,'redshift_available':.0001<=r.catalog<=.5,
         'max_gap':np.max(np.diff(t)) if len(t)>1 else np.nan,'snr':np.median(v[:,2]/e),
         'depth':23.9000656-2.5*np.log10(np.median(5*e*f/v[:,2]))}
    return out

def machine(x,y):
    w=np.array([len(y)/(5*np.sum(y==v)) for v in y])
    y1=(y==1).astype(int)
    a=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features=.35,random_state=SEED,n_jobs=2)
    b=LGBMClassifier(n_estimators=135,learning_rate=.04,max_depth=4,num_leaves=11,min_child_samples=10,
                    reg_lambda=2.,colsample_bytree=.65,n_jobs=2,verbosity=-1,random_state=SEED)
    l=make_pipeline(StandardScaler(),LogisticRegression(C=.04,max_iter=900,class_weight='balanced'))
    med=SimpleImputer(strategy='median')
    z=med.fit_transform(x)
    a.fit(z,y,sample_weight=w)
    b.fit(z,y1,sample_weight=np.where(y1==1,1.,len(y1[y1==1])/sum(y1==0)))
    l.fit(z,y1)
    assert a.classes_.tolist()==[0,1,2,3,4]
    return med,a,b,l

def predict(model,x):
    med,a,b,l=model
    z=med.transform(x)
    p=a.predict_proba(z)
    g=b.booster_.predict(z,raw_score=True,num_threads=1)
    ll=l.decision_function(z)
    # Equal-class rival margins retain distinct IIb and peculiar-Ia evidence.
    et=np.log((p[:,1]+.005)/(p[:,[0,2,3,4]].max(axis=1)+.005))
    return pd.DataFrame(dict(score=.45*et+.35*g+.20*ll,pec=p[:,3],IIb=p[:,2],Ia=p[:,0]),index=x.index)

def run():
    m,c=data()
    for h in DAYS:
        f=pd.read_parquet(W/f'physical_{h}.parquet')
        sup=pd.DataFrame([support(c[k],r,h) for k,r in m.iterrows()],index=m.index)
        sup['status']=f.known_status
        sup.to_parquet(W/f'features_{h}.parquet')
        for name,roles in [('inner',['fit']),('final',['fit','refit_only','inner'])]:
            y=truth(roles).map(group)
            ids=m.index[m.role.eq('inner') if name=='inner' else m.role.isin(['calibration','outer'])]
            out=pd.DataFrame(index=ids)
            for arm in ['known','free']:
                mask=f[arm+'_status'].eq('fit')
                x=f.filter(regex='^'+arm+'_').drop(columns=arm+'_status').replace([np.inf,-np.inf],np.nan)
                x.columns=x.columns.str[len(arm)+1:]
                tr=y.index[mask.loc[y.index]]
                test=ids[mask.loc[ids]]
                model=machine(x.loc[tr],y.loc[tr].to_numpy())
                p=predict(model,x.loc[test])
                out=out.join(p.add_prefix(arm+'_'))
                out[arm+'_status']=f[arm+'_status'].loc[ids]
                joblib.dump((model,list(x.columns),list(tr)),W/f'{name}_{h}_{arm}.joblib',compress=2)
                print(name,h,arm,len(tr),sum(y.loc[tr]==1),len(test),flush=True)
            out.to_parquet(W/f'{name}_physical_{h}.parquet')
if __name__=='__main__':
    if (W/'protocol.json').exists():raise RuntimeError('Training closed')
    with threadpool_limits(limits=1):run()


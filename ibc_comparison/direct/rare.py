"""Time-separated peculiar Ia and IIb screens, without using evaluation names as predictors."""
from extra import ROOT,HERE,np,pd,PEC,json
from extend_photometry import detections
from cohorts import clip
from extend_features import one,EMPTY
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
import joblib
from scipy.special import expit,logit
from sklearn.base import clone
def build():
    p=pd.read_csv(HERE/'extra.csv',index_col='parent',float_precision='round_trip')
    data=[]
    for path in (HERE/'rest').glob('*.json'):data+=json.loads(path.read_text())
    c=detections(pd.DataFrame(data))
    records=[]
    for k,r in p.iterrows():
        if r.oid not in c:continue
        a=c[r.oid]
        a=a[np.lexsort((a[:,3],a[:,0],a[:,1]))]
        a=a[np.r_[True,(np.diff(a[:,1])!=0)|(np.diff(a[:,0])>2/86400)]]
        v=clip(a)
        if v is None or len(v)<3 or v[0,0]+90>=60310:continue
        y=pd.Timestamp('1858-11-17')+pd.Timedelta(float(v[0,0]),unit='D')
        if y.year!=int(k[:4]):continue
        records.append((k,v[0,0],len(v),one(v,np.array([r.ext0,r.ext1]),r.z,EMPTY)))
    idx=[r[0] for r in records]
    q=p.loc[idx].copy()
    q['start']=[r[1] for r in records]
    q['n']=[r[2] for r in records]
    q['label']=q.type
    q['family']='Ia'
    q.to_csv(HERE/'rare_training.csv')
    pd.DataFrame([r[3] for r in records],index=idx).to_parquet(HERE/'rare_training.parquet')
    print('accepted',len(q),q.label.value_counts().to_dict(),flush=True)

def features(a):
    # Pure detection fits. No auxiliary spectral-line suppression features, availability or source labels.
    keep=[k for k in a if not (k.startswith('sed_line') or k.endswith('_flat'))]
    x=a[keep].copy()
    for b in (0,1):
        for t in [10,17,25,33,41,55]:
            x[f'dm{b}_{t}']=-2.5*np.log10(x[f'ia_b{b}_{t}'].clip(.02)/x[f'ia_b{b}_0'].clip(.02))
    for t in [0,10,17,25,33,41]:
        x[f'color_{t}']=-2.5*np.log10(x[f'ia_b0_{t}'].clip(.02)/x[f'ia_b1_{t}'].clip(.02))
    x['color_evolution']=x.color_17-x.color_0
    return x.replace([np.inf,-np.inf],np.nan)

def models():
    return [make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                        LogisticRegression(C=.03,class_weight='balanced',max_iter=500)),
            ExtraTreesClassifier(n_estimators=280,min_samples_leaf=2,max_features=.28,
                                 random_state=33,n_jobs=1,class_weight='balanced'),
            LGBMClassifier(random_state=301,n_estimators=88,min_child_samples=7,max_depth=4,num_leaves=9,
                           reg_lambda=2,learning_rate=.04,colsample_bytree=.65,verbosity=-1,n_jobs=1,class_weight='balanced')]
def fit(x,y):
    return [m.fit(x,y) for m in models()]
def predict(ms,x):
    z=np.array([m.predict_proba(x)[:,1] for m in ms])
    return np.stack([expit(logit(z.clip(.001,.999)).mean(axis=0)),np.min(z,axis=0)],axis=1)
def run():
    if not (HERE/'rare_training.parquet').exists():build()
    p=pd.read_csv(ROOT/'extended/objects.csv',index_col='parent')
    a=pd.read_csv(HERE/'rare_training.csv',index_col='parent')
    test=pd.read_csv(ROOT/'automatic/external_assisted.csv',index_col='parent').rename(columns={'type':'label'})
    tr=pd.concat([p,a],axis=0)
    assert tr.index.is_unique and tr.oid.is_unique and not set(tr.index)&set(test.index)
    samples=pd.concat([p[p.status=='later'],test])
    samples.loc[test.index,'year']=2024
    allx=features(pd.concat([pd.read_parquet(ROOT/'extended/physical_base_plain.parquet'),
        pd.read_parquet(HERE/'rare_training.parquet'),pd.read_parquet(ROOT/'automatic/fit_fixed.parquet')]))
    assert allx.index.is_unique
    rows=[]
    detail=[]
    for year in range(2021,2025):
        cutoff=(pd.Timestamp(year,1,1)-pd.Timestamp('1858-11-17')).days
        t=tr[tr.start+90<cutoff]
        d=samples[samples.year==year]
        assert not set(d.index)&set(t.index)
        o=pd.DataFrame(index=d.index)
        for tag,kind in [('pec',PEC),('IIb',['SN IIb'])]:
            eligible=t[t.family.eq('Ibc')|t.label.isin(kind)]
            y=eligible.label.isin(kind).astype(int).to_numpy()
            x=allx.loc[eligible.index].to_numpy()
            scores=np.empty((len(y),2))
            for l,r in StratifiedKFold(5,shuffle=True,random_state=329).split(x,y):
                scores[r]=predict(fit(x[l],y[l]),x[r])
            trained=fit(x,y)
            val=predict(trained,allx.loc[d.index].to_numpy())
            caps=scores[y==0].max(axis=0)
            o[tag]=val[:,0]
            o[tag+'_floor']=val[:,1]
            o[tag+'_alert']=val[:,0]>caps[0]
            o[tag+'_agree']=(val[:,1]>.5)&(val[:,0]>caps[0])
            for key in [0,1]:
                o[tag+'_cap'+str(key)]=caps[key]
            ids=d.index[d.family.eq('Ibc')|d.label.isin(kind)]
            a1=d.loc[ids].label.isin(kind)
            rows.append(dict(year=year,task=tag,train_target=int(y.sum()),train_Ibc=int((1-y).sum()),
                    evaluate_target=a1.sum(),evaluate_Ibc=(~a1).sum(),cut=caps[0],
                    auc=roc_auc_score(a1,o.loc[ids,tag]) if a1.nunique()==2 else np.nan,
                    ap=average_precision_score(a1,o.loc[ids,tag]) if a1.any() else np.nan))
            if year==2024:joblib.dump((trained,list(allx.columns),caps),HERE/(tag+'.joblib'),compress=1)
            print(rows[-1],flush=True)
        detail.append(o)
    pd.concat(detail).to_csv(HERE/'specialists.csv')
    pd.DataFrame(rows).to_csv(HERE/'rare_metrics.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()

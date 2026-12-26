"""Fixed gated probability mixture. No target-survey or outer-label fitting."""
from repair.common import *
from repair.baseline import modes
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.special import expit,logit
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from repair.freeze import sha
import joblib,json

def engineering(d):
    x=d.copy()
    # Band-relative features do not transmit a cross-band peak ratio.
    for j in [0,1]:
        for k in range(9):x[f'shape_{j}_{k}']/=x[f'shape_{j}_peak']
    groups=dict(
        morph=[k for k in x if k.startswith(('shape_0_','shape_1_')) and not k.endswith(('_peak','_lag'))],
        colour=[k for k in x if k.startswith(('shape_change','shape_colour'))],
        brightness=['level_0','level_1','level_max'],
        cadence=['epochs','obs_0_gap','obs_1_gap','obs_span'],
        coverage=['obs_n','obs_0_n','obs_1_n','obs_0_fit_support','obs_1_fit_support','obs_pairs','obs_span'],
        observing=[k for k in x if k.startswith('obs_')]+['epochs','quality','fit_failure'])
    groups['physical']=groups['morph']+groups['colour']
    groups['colour_control']=groups['colour']+groups['observing']
    groups['missing']=['mask_'+c for c in groups['physical']]
    x[groups['missing']]=x[groups['physical']].isna().astype(float)
    return x,groups

def pathway(a,b,labels,cols,savepath=None):
    keep=[k for k in cols if a[k].notna().any()]
    if not keep:return np.full((len(SEEDS),len(b)),(labels=='Ibc').mean())
    x,t=encode(a[keep],b[keep])
    def train(seed):
        model,y=forest(x,labels,t,seed,leaf=4,trees=64)
        if savepath:joblib.dump((model,keep,a[keep].median()),str(savepath)+str(seed)+'.joblib',compress=3)
        return y
    return np.array(Parallel(n_jobs=4,prefer='threads')(delayed(train)(s) for s in SEEDS))

def fusion(a,b,y,groups,diag=False,folder=None):
    prior=(y=='Ibc').mean()
    arms={}
    for name,cols in groups.items():
        if name not in ['morph','colour','observing'] and not diag:continue
        path=folder/name if folder and name in ['morph','colour','observing'] else None
        arms[name]=pathway(a,b,y,cols,path)
    # Missing colour has zero vote. No epochs imply a pure prevalence forecast.
    quality=(.15/b.quality.clip(lower=.01)).clip(upper=1).fillna(0)
    strength=(np.sqrt(b.epochs/8).clip(upper=1)*quality).to_numpy()
    colour=.45*(b.obs_pairs/3).clip(upper=1).to_numpy()
    weights=dict(morph=strength*(.90-colour),colour=strength*colour,observing=.10*strength)
    contributions={k:(arms[k]-prior)*w for k,w in weights.items()}
    arms['fusion']=prior+sum(contributions.values())
    assert ((arms['fusion']>=-1e-12)&(arms['fusion']<=1+1e-12)).all()
    arms['fusion']=np.clip(arms['fusion'],0,1)
    out=pd.DataFrame({k:d.mean(0) for k,d in arms.items()},index=b.index)
    out['prior']=prior
    for k,w in weights.items():
        out['w_'+k]=w
        out['delta_'+k]=contributions[k].mean(0)
    out['no_process']=out.fusion-out.delta_observing
    out['uncertainty']=arms['fusion'].std(0,ddof=1)
    for seed,d in zip(SEEDS,arms['fusion']):out[f'fusion_{seed}']=d
    return out

def calibrate(p,tr,b,train,groups,raw):
    probs=pd.Series(index=tr,dtype=float)
    for u,w in cv(tr,p.y):
        probs.loc[w]=fusion(train.loc[u],train.loc[w],p.loc[u,'family'],groups).fusion
    y=p.loc[tr,'y'].values
    z=lambda t:logit(np.clip(np.asarray(t),1e-5,1-1e-5))
    x,t=z(probs),z(raw)
    fit=LogisticRegression(C=1).fit(x[:,None],y)
    platt=fit.predict_proba(t[:,None])[:,1]
    iso=IsotonicRegression(out_of_bounds='clip').fit(probs,y)
    temp=minimize_scalar(lambda T:log_loss(y,expit(x/T)),bounds=(.3,5),method='bounded').x
    ans={'platt':platt,'isotonic':iso.predict(raw),'temperature':expit(t/temp)}
    params=dict(platt=[float(fit.intercept_[0]),float(fit.coef_[0,0])],temperature=temp,
                isotonic=[iso.X_thresholds_.tolist(),iso.y_thresholds_.tolist()])
    for key,g in [('fit_cal',p.failed),('density_cal',p['sparse'])]:
        result=platt.copy()
        for val in [False,True]:
            mask=(g.loc[tr]==val).values
            dest=(g.loc[b]==val).values
            if y[mask].sum()<5 or (1-y[mask]).sum()<5 or not dest.any():
                params[key+str(val)]='fallback to pooled Platt'
                continue
            m=LogisticRegression(C=1).fit(x[mask,None],y[mask])
            params[key+str(val)]=[float(m.intercept_[0]),float(m.coef_[0,0])]
            result[dest]=m.predict_proba(t[dest,None])[:,1]
        ans[key]=result
    return pd.DataFrame(ans,index=b),params,probs

def references(p,v,tr,b,dest):
    a=v[v.parent.isin(tr)]
    assert len(a)==5*len(tr)
    joint=[]
    for arm in ['AugShape','AugJoint','Villar']:
        g=a[a.view=='base'] if arm=='Villar' else a
        cols=[k for k in g if k.startswith(ARM[arm])]
        target=v[v.view=='base'].set_index('parent').loc[dest] if arm=='Villar' else b
        if arm=='Villar':
            factor=3631e6*10**(-.4*27.5)
            origin=p.loc[tr[0],'survey']
            convert=p.loc[dest,'survey']!=origin
            for k in cols:
                if k.endswith(('amplitude','beta','peak_flux')):
                    target.loc[convert,k]*=factor if origin=='ATLAS' else 1/factor
        x,t=encode(g[cols],target[cols])
        y=p.loc[g.parent,'family']
        def compute(seed):return forest(x,y,t,seed,3 if arm=='Villar' else 15)[1]
        estimates=np.array(Parallel(n_jobs=4,prefer='threads')(delayed(compute)(s) for s in SEEDS))
        if arm!='Villar':joint.append(estimates)
    return np.mean(joint,0),estimates

def main():
    p,v=matrices()
    raw=pd.read_parquet(M/'conditions.parquet').set_index(['parent','mode'])
    # A shortened view only knows whether a band lacks the seven required epochs.
    raw['fit_failure']=np.where((raw.obs_0_fit_support==0)|(raw.obs_1_fit_support==0),1.,np.nan)
    ix=raw.index.get_level_values('mode')=='base'
    raw.loc[ix,'fit_failure']=p.loc[raw.index.get_level_values('parent')[ix],'failed'].astype(float).values
    x,groups=engineering(raw)
    base=x.xs('base',level='mode')
    config={};folds=[];allrows=[];stresses=[];oofs=[];files=[]
    for year in [2019,2020,2021]:
        for s,other in [('ATLAS','ZTF'),('ZTF','ATLAS')]:
            tr,val=split(p,s,year)
            dest=val if year==2021 else val.append(split(p,s,year,other)[1])
            assert tr.intersection(dest).empty and p.loc[tr].start.max()+90<p.loc[dest].start.min()
            key=f'{s}_{year}'
            print('Fitting',key,len(tr),len(dest),flush=True)
            for ids,role in [(tr,'train'),(dest,'assessment')]:
                folds.append(p.loc[ids,['survey','start','year','status','label']].assign(fold=key,role=role).reset_index())
            index=pd.MultiIndex.from_product([dest,modes],names=['parent','mode'])
            b=x.loc[index]
            # Additional diagnostic controls are scored on the common base only.
            folder=M/'weights'/key
            folder.mkdir(parents=True,exist_ok=True)
            out=fusion(base.loc[tr],b,p.loc[tr,'family'],groups,folder=folder)
            for f in sorted(folder.glob('*.joblib')):files.append(dict(file=f.as_posix(),sha256=sha(f)))
            old,villar=references(p,v,tr,raw.loc[index],dest)
            out['OANet']=old.mean(0)
            for seed,d in zip(SEEDS,old):out[f'OANet_{seed}']=d
            stress=out[['fusion','OANet']].join(b[['obs_n','obs_pairs','last','later_blue']]).reset_index()
            stress['origin']=s
            stress['survey']=stress.parent.map(p.survey)
            stress['year']=stress.parent.map(p.year)
            stress['y']=stress.parent.map(p.y)
            stresses.append(stress)
            r=out.xs('base',level='mode').copy()
            r['Villar']=villar.mean(0)
            for seed,d in zip(SEEDS,villar):r[f'Villar_{seed}']=d
            for name,cols in groups.items():
                if name not in r:
                    r[name]=pathway(base.loc[tr],base.loc[dest],p.loc[tr,'family'],cols).mean(0)
            c,params,oof=calibrate(p,tr,dest,base.loc[tr],groups,r.fusion)
            config[key]=params
            oofs.append(oof.rename('uncalibrated').to_frame().assign(fold=key).reset_index())
            r=r.join(c).join(p.loc[dest]).join(base.loc[dest,['obs_span','obs_pairs','quality','epochs','level_max']])
            r['origin']=s
            r['design']=np.where(r.survey!=s,'transfer','development' if year<2021 else 'exposed')
            allrows.append(r.reset_index())
            if year==2021:
                frozen=pd.read_csv('results/predictions.csv',float_precision='round_trip').query('panel==@s').set_index('parent')
                for name in ['OANet','Villar']:np.testing.assert_allclose(r[name],frozen.loc[dest,name],atol=1e-12,rtol=0)
            print(key,'done',flush=True)
    save(pd.concat(folds),M/'folds.csv')
    save(pd.concat(allrows),M/'predictions.csv')
    save(pd.concat(stresses),M/'windows.csv')
    save(pd.concat(oofs),M/'calibration_inputs.csv')
    save(pd.DataFrame(files),M/'candidate_weights.csv')
    (M/'configuration.json').write_text(json.dumps(dict(features=groups,seeds=SEEDS,calibrators=config),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

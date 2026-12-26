"""Descriptive simplicity controls. Frozen threshold-free comparison on common eligible parents."""
from diagnose import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import log_loss
def exposure(h,g):
    curves=joblib.load(C/'streams.joblib');o=[]
    for oid,r in g.iterrows():
        e=curves[oid][0][np.fromstring(r.selected,dtype=int,sep=' ')]
        obs=e[np.isfinite(e[:,2])];assert len(obs)==r.measured
        timing=[len(e),np.ptp(e[:,0]),len(np.unique(np.floor(e[:,0]))),sum(e[:,1]==0)]
        support=[len(obs),sum(obs[:,1]==0),r.censored,r.forced]
        f=[]
        for b in [0,1]:
            a=obs[(obs[:,1]==b)&(obs[:,2]>=3*obs[:,3])]
            if not len(a):f.extend([np.nan]*3);continue
            mag=27.5-2.5*np.log10(a[:,2])-h.at[oid,'MWEBV']*[3.3,2.29][b]
            f.extend([min(mag),mag[-1]-mag[0] if len(a)>1 else np.nan,np.ptp(a[:,0])])
        first=np.nan
        good=obs[obs[:,2]>=3*obs[:,3]]
        for date in np.unique(np.floor(good[:,0])):
            subset=good[np.floor(good[:,0])==date]
            if len(set(subset[:,1]))<2:continue
            times=[];mags=[]
            for band in (0,1):
                t,_,flux,err=subset[subset[:,1]==band,:4].T
                wt=err**-2;times.append(np.average(t,weights=wt))
                mags.append(27.5-2.5*np.log10(np.average(flux,weights=wt))-[3.30,2.29][band]*h.at[oid,'MWEBV'])
            if abs(times[0]-times[1])<=.5:
                assert abs(np.mean(times)-obs[0,0]-r['first'])<1e-6
                first=mags[0]-mags[1];break
        o.append(timing+support+f+[first,r.color_change])
    return np.array(o,float)
def low(t,s):
    idx=np.argsort(-s);end=np.r_[np.diff(s[idx])!=0,True]
    return np.cumsum(t[idx])[end][np.cumsum(~t[idx])[end]<=.02*sum(~t)].max(initial=0)/sum(t)
def run():
    h,y,mods,res=load();s=mods['guard'];ok=s[:,3]>=0;z=np.load(C/'replay_inputs.npz')
    x=z['x'][z['modes'].tolist().index('guard'),:len(h)]
    assert np.array_equal(h.index,z['ids'][:len(h)]) and np.array_equal(np.isfinite(x).any(1),ok)
    u=exposure(h,res['guard'])
    assert np.allclose(u[ok,14],x[ok,94],equal_nan=True,atol=1e-5) and np.allclose(u[ok,15],x[ok,98],equal_nan=True,atol=1e-5)
    masks=np.load(root/'v101_102e/results/repair_oof.npz')
    out={'frozen':s[:,:3]}
    controls={'schedule4':u[:,:4],'support8':u[:,:8],'basic16':u,'logistic121':x,'trees16':u,'trees121':x}
    for name in controls:out[name]=np.full((len(h),3),np.nan)
    for k in range(5):
        m=np.load(root/f'v102s/results/rotations/rot{k:02}.npz')
        tr=ok&h.index.isin(masks['ids'][m['tr']]);ix=ok&h.index.isin(masks['ids'][m['ix']])
        assert not (tr&ix).any() and np.array_equal(ix,ok&(h.fold.values==k))
        for name,X in controls.items():
            learner=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+k,n_jobs=1) if name.startswith('trees') else LogisticRegression(C=.1,max_iter=1500)
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),learner)
            model.fit(X[tr],y[tr]);out[name][ix]=model.predict_proba(X[ix])
    rows=[]
    for name,arr in out.items():
        assert np.array_equal(ok,np.isfinite(arr).all(1));p=arr[ok];w=y[ok];t=w==2
        b=w!=1
        score=p[b,2]/np.maximum(p[b,0]+p[b,2],1e-12)
        rows.append(dict(model=name,AP=ap(t,p[:,2]),low=low(t,p[:,2]),auc=auc(t,p[:,2]),logloss=log_loss(w,p),Ia_Ibc_AUC=auc(t[b],score),
                         Ia_Ibc_AP=ap(t[b],score),Ia_Ibc_low=low(t[b],score)))
    print(report(rows,'controls').round(4).to_string(index=False))
    np.savez_compressed(P/'control_scores.npz',**out,ids=np.array(h.index,str),ok=ok,y=y)
    rows=[]
    for k in range(3):
        z=y[ok]==k;rows.append(dict(klass=k,actual=z.mean(),frozen=s[ok,k].mean(),constant_loss=-np.log(z.mean())))
    print(report(rows,'prior').round(4))
if __name__=='__main__':run()

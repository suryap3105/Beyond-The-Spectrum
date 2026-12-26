"""Compare early, spread and full views when training and evaluation share the observation pattern."""
from diagnose import *
from paired import distributions
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
import sys
sys.path.insert(0,str(root/'v101_102d_replication'))
from common_d import U,G,B
def work():
    masks=U.read(root/'v101_102e/results/repair_oof.npz')
    ii=np.flatnonzero(~masks['sp']);ids=masks['ids'][ii];y=masks['y'][ii]
    h=pd.read_csv(root/'v101s/results/joint_parents.csv',index_col=0,float_precision='round_trip').loc[ids]
    curves=joblib.load(U.U/'curves.joblib');ll=joblib.load(U.U/'limits.joblib')
    x=np.empty((3,len(ids),121),'f4')
    for j,i in enumerate(ii):
        whole=curves[i];first=whole[:7];pts=[]
        for b in (0,1):
            band=np.flatnonzero(whole[:,1]==b);n=sum(first[:,1]==b)
            if n==1:pts.append(band[0] if band[0]==0 else band[-1])
            elif n>1:pts.extend(band[np.rint(np.linspace(0,len(band)-1,n)).astype(int)])
        for a,d in enumerate([first,whole[sorted(pts)],whole]):
            assert B.usable(d) and d[0,0]==first[0,0]
            x[a,j],_=G.vec(d,ll[i],h.MWEBV.iloc[j])
        if (j+1)%600==0:print(j+1,flush=True)
    keys=['first7','spread7','all'];v={key:np.full((len(ii),3),np.nan) for key in keys}
    for fold in range(5):
        split=U.read(U.U/'rotations'/f'rot{fold:02}.npz')
        tr=np.isin(ii,split['tr']);te=np.isin(ii,split['ix'])
        assert not np.any(tr&te) and np.array_equal(te,h.fold.values==fold)
        for a,key in enumerate(keys):
            # Keep equal input dimension, supply the training median (zero only for entirely absent columns).
            X=x[a].copy();rows,cols=np.where(~np.isfinite(X))
            med=np.array([np.nanmedian(t) if np.isfinite(t).any() else 0. for t in X[tr].T])
            X[rows,cols]=med[cols]
            m=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+fold,n_jobs=1)
            m.fit(X[tr],y[tr]);v[key][te]=m.predict_proba(X[te])
    assert all(np.isfinite(z).all() for z in v.values())
    scores=distributions(y,v);rows=[]
    for key in keys:
        p=v[key];b=y!=1
        rows.append(dict(view=key,AP=scores[key][0,0],low=scores[key][0,1],loss=scores[key][0,2],
                    macro_F1_argmax=f1_score(y,p.argmax(1),average='macro'),Ia_Ibc_auc=auc(y[b]==2,p[b,2]/(p[b,0]+p[b,2]))))
    print(report(rows,'matched_controls').round(4).to_string(index=False))
    rows=[]
    for k1,k2 in [('first7','all'),('first7','spread7'),('spread7','all')]:
        for j,m in enumerate(['AP','low','loss']):
            d=scores[k2][:,j]-scores[k1][:,j]
            rows.append(dict(base=k1,view=k2,metric=m,change=d[0],lower=np.quantile(d[1:],.025),upper=np.quantile(d[1:],.975)))
    print(report(rows,'matched_intervals').round(4).to_string(index=False))
    np.savez_compressed(P/'matched_scores.npz',ids=ids,y=y,**v)
if __name__=='__main__':work()

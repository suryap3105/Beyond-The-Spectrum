"""Matched tree controls. Independent heads with the same graphs as neural experiments."""
from graph_f import *
from sklearn.ensemble import ExtraTreesClassifier
import warnings
warnings.filterwarnings('ignore',message='Skipping features without any observed values')
def fit():
    h,Y,sp,ref,x,s,pts=source()
    y=Y[sp];ok=s.usable.to_numpy();z,u=channels(x,pts)
    hist=np.load(ROOT/'paper_diagnostics/graph_study/comparison.npz')
    assert np.array_equal(hist['ids'],h.index[sp][ok])
    for k in range(5):
        tr,ca,th,te=local_roles(h,sp,ok,k);idx=np.r_[ca,th,te];out={}
        def add(tag,v):
            out[tag+'0']=v[idx];out[tag+'1']=temperature(v,y,ca)[0][idx]
        base=forest(k).fit(x[tr].astype('f4'),y[tr]).predict_proba(x.astype('f4'))
        np.testing.assert_allclose(base[te],hist['ET_flat'][np.searchsorted(np.flatnonzero(ok),te)])
        add('flatET',base)
        for key,route,aware,phase,control in [('self',1,0,0,'none'),('common',0,1,1,'real'),('plain',1,0,0,'real'),('aware',1,1,1,'real')]:
            a,_=inputs(z,u,x,tr,route,1,aware,phase,control=control,salt=k)
            for wt in [0,1]:
                w=1/np.sqrt(np.bincount(y[tr])[y[tr]]) if wt else np.ones(len(tr))
                heads=[]
                for i in range(3):
                    clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,max_features='sqrt',random_state=1072+k,n_jobs=1)
                    clf.fit(a[i,tr],(y[tr]==i).astype(int),sample_weight=w/w.mean());heads.append(clf.predict_proba(a[i])[:,1])
                v=np.column_stack(heads).clip(1e-9);add('tree_'+key+str(wt),v/v.sum(1,keepdims=True))
        np.savez_compressed(P/f'trees{k}.npz',idx=idx,**out)
        print('Trees',k,flush=True)
if __name__=='__main__':fit()

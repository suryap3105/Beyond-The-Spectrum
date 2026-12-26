"""Audit rare-class suppression within leaves and vary leaf size on the same training parents."""
from common import *
import warnings
warnings.filterwarnings('ignore',message='Skipping features without any observed values')
def run():
    h,y,x,q,s=data();R=Record(h,y);audit=[]
    old=np.load(G/'comparison.npz')
    for k,tr,ca,th,te in rotations(h):
        for leaf in (1,5,15):
            f=forest(k).set_params(extratreesclassifier__min_samples_leaf=leaf)
            f.fit(x[tr],y[tr]);v=f.predict_proba(x)
            R.add('leaf'+str(leaf),v,th,te)
            if leaf==5:np.testing.assert_allclose(v[te],old['ET_flat'][te])
            xt=f[:-1].transform(x[te]);es=f[-1].estimators_
            prob=np.stack([e.predict_proba(xt) for e in es])
            counts=np.stack([e.tree_.n_node_samples[e.apply(xt)] for e in es])
            np.testing.assert_allclose(prob.mean(0),v[te])
            for j,i in enumerate(te):
                audit.append(dict(parent=h.index[i],truth=cls[y[i]],subtype=h.subtype.iloc[i],leaf=leaf,
                    n_train=counts[:,j].mean(),zero_Ibc=np.mean(prob[:,j,2]==0),
                    Ibc_largest=np.mean(prob[:,j,2]>prob[:,j,:2].max(1)),forest_p=v[i,2],max_prob=v[i].max(),
                    assigned=cls[v[i].argmax()],fold=k))
        print('leaf',k,flush=True)
    a=table(audit,'leaves_by_event')
    print(a.groupby(['leaf','truth'])[['n_train','zero_Ibc','Ibc_largest','forest_p']].mean().round(4),flush=True)
    R.save('leaf_size')
if __name__=='__main__':run()

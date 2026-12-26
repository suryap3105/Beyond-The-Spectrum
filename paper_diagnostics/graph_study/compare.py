"""Matched sparse training for learner, weights, head structure, and ablations."""
from common import *
import warnings
warnings.filterwarnings('ignore',message='Skipping features without any observed values')
def run():
    h,y,x,q,s=data();R=Record(h,y)
    ref=np.load(G.parent/'control_scores.npz')
    extra=ref['trees121'][ref['ok']]
    for k,tr,ca,th,te in rotations(h):
        pred,md=frozen(x,k)
        p=pred(x);np.testing.assert_allclose(p[te],q[te,:3],atol=2e-8)
        R.add('frozen',p,th,te);R.add('original_raw',pred(x,True),th,te)
        for name in ['ET','LGB']:
            for wt in (0,1):
                w=1/np.sqrt(np.bincount(y[tr])[y[tr]]) if wt else np.ones(len(tr))
                def fit(j,kind):
                    t=tr[j];v=w[j]
                    target=y[t] if kind<0 else (y[t]==kind).astype(int)
                    model=forest(k) if name=='ET' else clone(md['flat' if kind<0 else 'cond'])
                    opts={} if not wt else {('extratreesclassifier__' if name=='ET' else '')+'sample_weight':v/v.mean()}
                    model.fit(x[t],target,**opts)
                    return model.predict_proba(x)
                multi=fit(np.ones(len(tr),bool),-1)
                if name=='ET' and not wt:np.testing.assert_allclose(multi[te],extra[te])
                c=fit(y[tr]!=1,2)[:,1]
                parts={'flat':multi,'hier':np.c_[(1-multi[:,1])*(1-c),multi[:,1],(1-multi[:,1])*c]}
                if not wt:
                    v=np.stack([fit(np.ones(len(tr),bool),i)[:,1] for i in range(3)],axis=1)
                    parts['ovr']=v/v.sum(1)[:,None]
                for key,z in parts.items():
                    tag=name+'_'+key+('_weighted' if wt else '')
                    R.add(tag,z,th,te);R.add(tag+'_temp',cal(z,y,ca),th,te)
        for g,cols in {**groups,'all_color':colors,'support_uncertainty':groups['support']+groups['fit_uncertainty']}.items():
            a=np.delete(x,cols,axis=1)
            v=forest(k).fit(a[tr],y[tr]).predict_proba(a)
            R.add('drop_'+g,v,th,te)
        for g,a in [('availability_only',np.isfinite(x).astype(float)),('support_only',x[:,groups['support']]),('color_only',x[:,colors])]:
            R.add(g,forest(k).fit(a[tr],y[tr]).predict_proba(a),th,te)
        print('fold',k,flush=True)
    R.save('comparison')
if __name__=='__main__':run()

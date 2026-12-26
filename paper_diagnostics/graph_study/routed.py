"""Exploratory parallel one-vs-rest classifiers using class-specific subgraphs."""
from neighbors import *
def run():
    h,y,x,q,s=data();R=Record(h,y);log=[]
    old=np.load(G/'neighbors.npz')
    # Choose each relation once. Run every head on every candidate. No true-class routing.
    for k,tr,ca,th,te in rotations(h):
        a=transform(x,tr);blank=np.zeros_like(a)
        col=edges(a,tr,[76,77,78,94,95,96,98,99,102,103,104,105,106])[0]@a
        shape=edges(a,tr,groups['band_shape']+groups['fit_shape'])[0]@a
        vals={}
        for tag,b,c in [('color',col,blank),('shape',shape,blank),('dual',col,shape)]:
            z=np.c_[a,b,c]
            raw=np.stack([heads(z,y,tr,912+13*k+r,False) for r in range(3)]).mean(0)
            np.testing.assert_allclose((raw/raw.sum(1,keepdims=True))[te],old[tag+'_independent'][te])
            vals[tag]=raw
        for name,channels in [('specialists',['color','shape','dual']),('reversed',['shape','color','dual'])]:
            raw=np.stack([vals[key][:,j] for j,key in enumerate(channels)],axis=1)
            p=raw/raw.sum(1,keepdims=True);R.add(name,p,th,te)
            R.add(name+'_temp',cal(p,y,ca),th,te)
        # ExtraTrees with colour neighbours for Ia, shape for II, both for Ibc.
        for name,part in [('tree_specialists',[np.c_[a,col],np.c_[a,shape],np.c_[a,col,shape]]),('tree_self',[a]*3)]:
            pr=[]
            for i,u in enumerate(part):
                model=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+k,n_jobs=1)
                pr.append(model.fit(u[tr],(y[tr]==i).astype(int)).predict_proba(u)[:,1])
            raw=np.column_stack(pr);R.add(name,raw/raw.sum(1,keepdims=True),th,te)
        print('specialists',k,flush=True)
    R.save('routed')
if __name__=='__main__':run()

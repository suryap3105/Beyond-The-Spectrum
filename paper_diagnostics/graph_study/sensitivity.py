"""Check whether graph feature augmentation survives clipping, dimension and seed controls."""
from neighbors import *
def run():
    h,y,x,q,s=data();R=Record(h,y);rows=[]
    desc={}
    check=np.load(G/'neighbors.npz')
    for k,tr,ca,th,te in rotations(h):
        a=transform(x,tr)
        shape=groups['band_shape']+groups['fit_shape']
        col=[76,77,78,94,95,96,98,99,102,103,104,105,106]
        results={'clipped':a,'copy':np.c_[a,a,a]}
        for u in [4,8,16]:
            b=edges(a,tr,col,u)[0]@a;c=edges(a,tr,shape,u)[0]@a
            results['dual'+str(u)]=np.c_[a,b,c]
            if u==8:
                results['color8']=np.c_[a,b];results['shape8']=np.c_[a,c]
                # Two separate randomly connected subgraphs, equal number of coordinates.
                results['random_pair']=np.c_[a,edges(a,tr,None,8,1000+k)[0]@a,edges(a,tr,None,8,2000+k)[0]@a]
        for name,w in results.items():
            probs=[]
            for i in range(3):
                model=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=735+k+100*i,n_jobs=1)
                v=model.fit(w[tr],y[tr]).predict_proba(w);probs.append(v)
                if name=='dual8' and i==0:np.testing.assert_allclose(v[te],check['ET_plus_dual'][te])
                desc.setdefault((name,i),np.zeros_like(v))[te]=v[te]
            R.add(name,np.mean(probs,axis=0),th,te)
        print('graph controls',k,flush=True)
    for (name,i),v in desc.items():rows.append(dict(model=name,seed=i,**report_metrics(y,v)))
    table(rows,'seed_controls');R.save('sensitivity')
if __name__=='__main__':run()

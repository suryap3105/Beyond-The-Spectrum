from ab import *
import spp_bridge as b
import jax,jax.numpy as jnp
from jax import random
import time,importlib.metadata as md
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
def run():
    a,h=before('a_svi.py','spp_bridge.py')
    confirmed('a_input')
    df=pd.read_parquet(D/'a_input/lightcurves.parquet')
    groups={i:v[['t','band','flux','sigma']].to_numpy(np.float32) for i,v in df.groupby('idx')}
    s=b.sampler()
    assert list(s._priors._relative_idxs)==list(range(7))
    s.reset()
    assert s._svi_state.mutable_state is None
    def single(i,x):
        key=random.fold_in(random.key(42),i)
        state=s._svi_state._replace(rng_key=key)
        t,band,f,e=x.T
        m=jnp.arange(7)[:,None]+7*(1-band.astype(jnp.int32))[None,:]
        r=b.lax_helper_function(s._svi,state,s.num_iter,t=t,obsflux=f,uncertainties=e,parameter_map=m)
        q=s._svi.get_params(r)
        return jnp.stack([jnp.concatenate([q[k+'_base'],q[k+'_relative']]) for k in ['loc','scale']])
    batched=jax.jit(jax.vmap(single))
    t0=time.monotonic()
    folder=D/'.temp/fit_svi'
    folder.mkdir(exist_ok=True)
    lock=Lock()
    done=[]
    def batch(z):
        n,ids=z
        path=folder/(str(n)+'_'+str(ids[0])+'.npz')
        if not path.exists():
            x=np.zeros((len(ids),n,4),np.float32)
            for j,i in enumerate(ids):
                x[j,:,1]=groups[i][0,1]
                x[j,:,3]=1.e8
                x[j,:len(groups[i])]=groups[i]
            values=np.asarray(batched(np.array(ids,dtype=np.int32),x))
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:np.savez(f,ids=ids,v=values)
            tmp.replace(path)
        block=np.load(path)
        assert np.array_equal(block['ids'],ids)
        with lock:
            done.extend(ids)
            if len(done)%256<32 or len(done)<40:print(len(done),round(time.monotonic()-t0,1),flush=True)
        return block['v']
    jobs=[]
    for lo,n in [(0,32),(32,64),(64,128)]:
        ids=[i for i in groups if lo<len(groups[i])<=n]
        for i in range(0,len(ids),32):jobs.append((n,ids[i:i+32]))
    with ThreadPoolExecutor(4) as t:chunks=list(t.map(batch,jobs))
    ids=np.concatenate([j[1] for j in jobs])
    assert sorted(ids.tolist())==list(range(3688))
    fits=np.concatenate(chunks)[np.argsort(ids)]
    good=np.isfinite(fits).all(axis=(1,2))&(fits[:,1]>0).all(axis=1)
    out=D/'a_svi';out.mkdir()
    np.save(out/'params.npy',fits)
    write(out/'support.csv',pd.DataFrame({'idx':a.idx,'ok':good}))
    finish(out,modules=b.fingerprints,parameters=s._priors._params.tolist(),logged=s._priors._logged.tolist(),success=int(good.sum()),
       versions={p:md.version(p) for p in ['numpy','numpyro','jax','jaxlib','superphot-plus','pandas','scipy','scikit-learn','lightgbm']})
    print('SVI complete',good.sum(),len(a))
if __name__=='__main__':run()

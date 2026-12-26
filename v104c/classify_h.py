"""All estimators are trained on the current rotation's training parents only."""
from common_h import *
from scipy.special import softmax
def bootstrap(t,k,i):
    rng=np.random.default_rng(104097+100*k+i)
    bins=K.h.iloc[t].groupby(['truth','quality','origin']).indices.values()
    a=np.sort(np.concatenate([rng.choice(t[j],size=len(j)) for j in bins]))
    assert len(a)==len(t) and set(a)<=set(t)
    return a
def train(tr,seed,full):
    # The first two classifiers exactly reproduce the V10.2C corrected flat and conditional controls.
    flat,cond=E.fit_one('pair_corrected',tr,seed)
    models=dict(flat=flat,cond=cond)
    y=K.y[tr]
    w=1/np.sqrt(np.bincount(y)[y])
    def binary(name,response,mask,inc,view='pair_corrected'):
        m=T.A.model('lgb',seed+inc)
        v=w[mask]
        assert set(response[mask].astype(int))=={0,1}
        m.fit(K.features[view][tr[mask]],response[mask].astype(int),sample_weight=v/v.mean())
        models[name]=m
    all0=y>=0
    binary('peak_pair',y==2,y!=1,1,'gr_peak')
    if full:
        binary('cc',y!=0,all0,2)
        binary('within',y==2,y!=0,3)
        binary('ii',y==1,all0,4)
        binary('direct',y==2,all0,5)
        binary('iaii',y==1,y!=2,6)
    return models
def logits(p):return logit(np.clip(p,1.e-12,1-1.e-12))
def heads(models,x,z,all_heads=True):
    def pred(k):
        return models[k].predict_proba(z if k=='peak_pair' else x)[:,1]
    f=models['flat'].predict_proba(x)
    r=pred('cond');s=pred('peak_pair');b=expit((logits(r)+logits(s))/2)
    def split(h,a):
        return np.column_stack([(1-h)*(1-a),h,(1-h)*a])
    out=dict(bridge=split(f[:,1],b),conditional=split(f[:,1],r))
    if all_heads:
        cc=pred('cc');within=pred('within');ii=pred('ii');u=pred('direct');ab=pred('iaii')
        # Least-squares projection of three pairwise log odds onto a consistent three-class scale.
        l10=logits(ab);l20=logits(r);l21=logits(within)
        pair=softmax(np.column_stack([-l10-l20,l10-l21,l20+l21])/3,axis=1)
        out.update(flat=f,peak_pair=split(f[:,1],s),cc_first=np.column_stack([1-cc,cc*(1-within),cc*within]),
                   ii_first=split(ii,r),ii_bridge=split(ii,b),direct=np.column_stack([(1-u)*(1-ab),(1-u)*ab,u]),
                   pairwise=pair,blend=.5*(out['bridge']+pair))
    for p in out.values():
        assert np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1.,atol=1e-10,rtol=0)
    return out
def train_fold(k):
    dst=M/f'fit{k:02}.joblib'
    if dst.exists():
        assert joblib.load(dst)['stamp']==B.sha(R/'classifiers_seal.json')
        return
    s=K.roles(k);tr=s['train']
    seeds=K.seed(k)
    groups=[tr]+[bootstrap(tr,k,i) for i in range(NBOOT)]
    pack=[train(t,seeds,i==0) for i,t in enumerate(groups)]
    a=read(A/'scores'/f'pool{k:02}.npz')
    for name in s:assert np.array_equal(s[name],a[name])
    j=a['pos'];z=heads(pack[0],K.features['pair_corrected'][j],K.features['gr_peak'][j])
    np.testing.assert_allclose(z['conditional'],a['pair_corrected'][:,:3],atol=1e-12,rtol=0)
    if 'corrected' in a:np.testing.assert_allclose(z['flat'],a['corrected'][:,:3],atol=1.e-12,rtol=0)
    tmp=dst.with_suffix('.tmp')
    joblib.dump(dict(groups=groups,models=pack,seed=seeds,stamp=B.sha(R/'classifiers_seal.json')),tmp,compress=1)
    tmp.replace(dst)
    if k<5 or k%5==4:print('Fits',k,len(tr),flush=True)
def run():
    check('design')
    lock('classifiers',[R/'design_seal.json',P/'classify_h.py'])
    init()
    with ThreadPoolExecutor(2) as pool:list(pool.map(train_fold,[*range(5),30,31,*range(32,42),*range(5,30)]))
    lock('models',[R/'classifiers_seal.json',*[M/f'fit{k:02}.joblib' for k in range(42)]])
if __name__=='__main__':run()

"""Join only candidate-eligible development measurements. Score fresh parents before augmentation."""
from visits_a import *
import classify_h as G,predict_h as Y
Z=U.Z;Q=U.Q;N=U.N
POL=['conditional','bridge']
def outputs(rows,name):pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False)
def check(k):return U.C.verify(R/(k+'_seal.json'))
def lock(k,items):
    path=R/(k+'_seal.json')
    if not path.exists():
        assert all(f.is_file() for f in items)
        U.C.lock(path,items)
    print(k,check(k),flush=True)
def freeze():
    for name in ['design','forecast','models','policy','risk']:U.check(name)
    prior=[H/'reproduction.json',A/'joint_parents.csv',A/'parents.csv',A/'screen.csv.gz',A/'outside_screen.csv',A/'review_queue.csv',
        A/'quarantine.csv',J/'sources/additional/bts_all.csv',ROOT/'v101_102r/sources/wise.csv',ROOT/'v101_102r/sources/records.json',
        U.U/'curves.joblib',U.U/'limits.joblib',U.D/'features.npz',U.R/'heldout.npz',*U.M.glob('fit*.joblib'),*U.F.glob('fold*.npz')]
    sources=[P/s for s in ['design.json','settings.json','fetch_a.py','identify_a.py','lookup_a.py','admit_a.py','visits_a.py','features_a.py']]
    results=[R/(s+'.csv') for s in ['candidate_screen','matches','counterparts','request','original_visits','original_added','new_visits','new_added','admission','new_parents']]
    lock('data',[*prior,*sources,*results,*S.glob('*'),R/'new.joblib',R/'original.joblib'])
def vec(d,l,e):
    z=pack(d,l,e)
    x=np.r_[z['observer'],z['measured'],z['anchored'],z['diagnostic']]
    peak=np.r_[z['gr'],z['anchored'][0]]
    assert not np.isinf(x).any()
    return x.astype('f4'),peak.astype('f4')
def new_data():return df(R/'new_parents.csv')
def old_data():
    h=history()
    h['field']=df(A/'parents.csv').field
    return h
def frozen(k,x,z,keys=POL):
    pack0=joblib.load(U.M/f'fit{k:02}.joblib')['models'][0]
    raw=G.heads(pack0,x,z,False)
    with np.load(U.F/f'fold{k:02}.npz') as f:
        out={}
        for key in keys:
            j=f['keys'].tolist().index(key)
            p=U.T.predict(Y.raw3(raw[key]),0,2,f['terms'][j,0,:,0].copy())
            out[key]=Y.decide(p,f['cutoffs'][j])
        return out
def make():
    freeze()
    a=new_data();h=old_data();U.init()
    assert not set(a.index)&set(h.index) and not set(a.parent)&set(h.parent)
    sample=joblib.load(R/'new.joblib');extra=joblib.load(R/'original.joblib');lim=joblib.load(U.U/'limits.joblib')[:N]
    original=joblib.load(U.U/'curves.joblib')[:N]
    assert list(extra)==list(h[~h.quality].index)
    n=len(a)
    X=K.features['pair_corrected'][:N];Z0=K.features['gr_peak'][:N]
    x=np.full((3,N+n,X.shape[1]),np.nan,'f4');z=np.full((3,N+n,Z0.shape[1]),np.nan,'f4')
    x[:,:N]=X;z[:,:N]=Z0
    for i,(oid,row) in enumerate(pd.concat([h,a]).iterrows()):
        if i<N and row.quality:continue
        w=extra[oid] if i<N else sample['visits'][oid];l=lim[i] if i<N else sample['limits'][oid]
        if i<N:assert np.array_equal(w['base'],original[i])
        for j,label in enumerate(['base','det','full']):
            d=w[label]
            assert abs(d[0,0]-row.trigger)<1.e-6 and d[-1,0]<=row.trigger+90+1.e-7 and (l[:,0]<0).all()
            if i<N and j==0:
                if i%151==0:
                    u,v=vec(d,l,row.MWEBV)
                    np.testing.assert_allclose(u,X[i],atol=1.e-5,equal_nan=True)
                    np.testing.assert_allclose(v,Z0[i],atol=1.e-5,equal_nan=True)
                continue
            if j and np.array_equal(d,w['base' if j==1 else 'det']):x[j,i]=x[j-1,i];z[j,i]=z[j-1,i]
            else:x[j,i],z[j,i]=vec(d,l,row.MWEBV)
    assert np.isfinite(x).any(2).all() and np.isfinite(z).any(2).all()
    U.write(R/'features.npz',ids=np.r_[h.index.to_numpy(str),a.index.to_numpy(str)],x=x,z=z)
    fold=np.array([int(hashlib.sha256(('101a|'+k).encode()).hexdigest()[:8],16)%5 for k in a.index])
    pred={};scores=[]
    for case,j in [('base',0),('full',2)]:
        for k in range(5):
            for key,val in frozen(k,x[j,N:],z[j,N:]).items():pred.setdefault(key+'_'+case,[]).append(val)
    out={t:np.stack(v) for t,v in pred.items()}
    U.write(R/'fresh.npz',ids=a.index.to_numpy(str),fold=fold,**out)
    lock('transfer',[R/'data_seal.json',R/'features.npz',R/'fresh.npz'])
    y=a.truth.map(B.codes).to_numpy(int)
    for key,v in out.items():
        for name,j in [('all',y>=0),('sparse',~a.quality.to_numpy())]:
            for k,g in enumerate([*v,v[fold,np.arange(n)]]):
                scores.append(dict(key=key,group=name,rep=k if k<5 else 'assigned',**U.metric(y[j],g[j])))
    outputs(scores,'fresh_transfer')
    print(pd.DataFrame(scores).query("rep=='assigned'")[['key','group','enrolled','Ibc','TP','FP','AP']].round(4).to_string(index=False))
if __name__=='__main__':make()

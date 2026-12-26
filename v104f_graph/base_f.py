"""V10.4F. Historical development data only, no external evaluation joins."""
from pathlib import Path
import sys,itertools,json,hashlib,time
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'paper_diagnostics/graph_study'))
from common import np,pd,joblib,expit,softmax,forest,logit,cal,frozen,cls,auc,ap,low
from neighbors import adam
C=ROOT/'v101_102c/results'
A=ROOT/'v101_102e/results/repair_oof.npz'
def save(data,name):
    f=pd.DataFrame(data);f.to_csv(P/(name+'.csv'),index=False);return f
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
    a=np.load(A);ids=a['ids']
    h=pd.read_csv(ROOT/'v101s/results/joint_parents.csv',index_col=0,float_precision='round_trip').loc[ids]
    assert h.parent.is_unique and h.index.is_unique and len(ids)==4577 and a['test'].all()
    assert np.array_equal(h.truth.map({'Ia':0,'II':1,'Ibc':2}),a['y'])
    assert np.array_equal(~h.quality,a['sp'])
    return h,a['y'],a['sp'],a['frozen']
def roles(h,k):
    f=np.load(ROOT/f'v102s/results/rotations/rot{k:02}.npz')
    parts=[f[j] for j in ['tr','ca','th','ix']]
    t=np.concatenate(parts);assert len(t)==len(np.unique(t)) and max(t)<len(h)
    assert set(parts[3])==set(np.flatnonzero(h.fold.to_numpy()==k))
    return parts
def source(mode='guard'):
    h,y,sp,reference=load()
    pre=np.load(C/'replay_inputs.npz')
    sid=h.index[sp]
    assert np.array_equal(pre['ids'][:len(sid)],sid)
    x=pre['x'][list(pre['modes']).index(mode),:len(sid)].astype(float)
    a=pd.read_csv(C/'schedules.csv',float_precision='round_trip')
    s=a[a['mode']==mode].set_index('object_id').loc[sid]
    assert s.spent.max()<=6 and np.array_equal(s.usable,np.isfinite(x).any(1))
    curves=joblib.load(C/'streams.joblib')
    points=[]
    for oid,b in s.iterrows():
        w=curves[oid][0][np.fromstring(b.selected,dtype=int,sep=' ')]
        z=w[np.isfinite(w[:,2])]
        if mode.endswith('_direct'):z=z[z[:,4]==0]
        assert len(z)==b.measured
        points.append(z[:,:4])
    if mode=='guard':assert np.array_equal(np.isfinite(x).any(1),reference[sp,3]>=0)
    return h,y,sp,reference,x,s,points
def local_roles(h,sp,ok,k):
    parts=roles(h,k)
    return [np.flatnonzero(ok&np.isin(np.flatnonzero(sp),a)) for a in parts]
def temperature(p,y,ca):
    from scipy.optimize import minimize_scalar
    z=np.log(p.clip(1e-10))
    def loss(t):return -np.log(softmax(z[ca]*t,axis=1)[np.arange(len(ca)),y[ca]]).mean()
    beta=minimize_scalar(loss,method='bounded',bounds=(.2,2.5)).x
    return softmax(z*beta,axis=1),beta
def cutoff(y,v):
    # v103c/calibrate_k.py operating. Keep all equal scores at the same cutoff.
    t=y==2;ids=np.argsort(-v,kind='stable')
    end=np.r_[np.diff(v[ids])!=0,True]
    tp=np.cumsum(t[ids])[end];fp=np.cumsum(~t[ids])[end];b=v[ids][end]
    r=tp/sum(t);f=fp/sum(~t)
    valid=(f<=.02)&(.083*r>=.70*(.083*r+.917*f))&(tp>0)
    if not valid.any():return np.nextafter(1.,2.)
    return b[np.flatnonzero(valid)[np.argmax(tp[valid])]]
def decide(p,b):
    d=np.where(p[:,2]>=b,2,(p[:,1]>p[:,0]).astype(int))
    return np.c_[p,d]
def dense_data(h):
    a=np.load(ROOT/'v102c/results/features.npz')
    assert np.array_equal(a['ids'][:len(h)],h.index)
    return np.column_stack([a[k][:len(h)] for k in ('observer','measured','anchored','diagnostic')]).astype('f4')
def trial_names():
    return ['g'+''.join(map(str,t)) for t in itertools.product((0,1),repeat=6)]
MAIN='g111111'
if __name__=='__main__':
    h,y,sp,r,x,s,points=source()
    full=dense_data(h);full[sp]=x;ok=np.isfinite(full).any(1)
    checks=[];hold={}
    for k in range(5):
        tr,ca,th,te=roles(h,k)
        a=np.load(ROOT/f'v104c/results/forecasts/fold{k:02}.npz')
        pred,models=frozen(full,k)
        u=te[ok[te]]
        pp=pred(full[u]);np.testing.assert_allclose(pp,r[u,:3],atol=2e-8)
        j=a['keys'].tolist().index('conditional');b=float(a['cutoffs'][j])
        np.testing.assert_array_equal(decide(pp,b)[:,3],r[u,3])
        use=th[ok[th]&~sp[th]]
        hold['dense'+str(k)]=pred(full[use]);hold['id'+str(k)]=use
        use=th[ok[th]&sp[th]];hold['sparse'+str(k)]=pred(full[use]);hold['sid'+str(k)]=use
        checks.append(dict(fold=k,original_cut=b,n_test=len(te),sparse_usable=sum(sp[u]),sparse_unscored=len(te)-len(u),test_Ibc=sum(sp[te]&(y[te]==2))))
    print(save(checks,'roles').to_string(index=False))
    np.savez_compressed(P/'cut_inputs.npz',**hold)
    print('Unscored',s.loc[~s.usable,['spent','censored','measured','elapsed']].describe().round(2))
    print('Sealed plan',digest(P/'design.json'))
    (P/'plan.sha256').write_text(digest(P/'design.json')+'\n')

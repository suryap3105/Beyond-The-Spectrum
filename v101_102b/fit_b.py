"""Independent supplements for training, calibration and cutoff roles. Frozen original test sets."""
from measure_b import *
import fit_a as W
from concurrent.futures import ThreadPoolExecutor
N=U.N;D=R/'fits'
# (which roles, input, add fitting parents, add calibration, add cutoff, include delayed)
SPEC={'baseline':('role',1,0,0,0,0),'det':('role',0,1,0,0,0),'trained':('role',1,1,0,0,0),
      'cal_cut':('role',1,0,1,1,0),'complete':('role',1,1,1,1,0),'extended':('role',1,1,1,1,1)}
MORE={'initial':('original_role',1,1,1,1,0),'cal_only':('role',1,0,1,0,0),'cut_only':('role',1,0,0,1,0)}
def write_export(h,curves,x,z,mask,key):
    roster=h[mask].copy()
    data=dict(ids=roster.index.to_numpy(str),truth=roster.truth.to_numpy(str),parents=roster.parent.to_numpy(str),
              role=roster.role.to_numpy(str),delayed=roster.delayed.to_numpy(bool),x=x[:,mask],z=z[:,mask])
    for label in ['base','full','limits']:
        seq=[curves[oid][label] for oid in roster.index]
        data[label]=np.vstack(seq);data[label+'_offsets']=np.cumsum([0]+list(map(len,seq)))
    U.write(R/(key+'.npz'),**data)
def export():
    h=df(R/'sparse.csv');a=joblib.load(R/'new.joblib')
    x=np.empty((2,len(h),121),'f4');z=np.empty((2,len(h),69),'f4')
    for i,(oid,r) in enumerate(h.iterrows()):
        w=a[oid]
        for k,key in enumerate(['base','full']):
            v=w[key];assert abs(v[0,0]-r.trigger)<1e-7 and v[-1,0]<=r.trigger+90+1e-7
            x[k,i],z[k,i]=G.vec(v,w['limits'],r.MWEBV)
    for key,mask in [('development',np.ones(len(h),bool)),('training',h.role.eq('train').values),('primary_training',(h.role.eq('train')&~h.delayed).values)]:
        write_export(h,a,x,z,mask,key)
    assignment=np.array([int(hashlib.sha256(('test-B|'+p).encode()).hexdigest()[:8],16)%5 for p in h.parent])
    # Single preassigned model per object. The reserved testing rows remain separate.
    result={}
    for k in range(5):
        j=assignment==k
        for q,label in enumerate(['base','full']):
            for pol,v in G.frozen(k,x[q,j],z[q,j]).items():
                result.setdefault(pol+'__'+label,np.full((len(h),4),np.nan))[j]=v
    U.write(R/'frozen_new.npz',ids=h.index.to_numpy(str),assignment=assignment,**result)
    print('Exported independent histories',len(h),flush=True)
def init():
    global h,xx,zz,assign
    U.init();h=df(R/'sparse.csv');b=U.read(R/'development.npz')
    assign=U.read(R/'frozen_new.npz')['assignment']
    assert np.array_equal(b['ids'],h.index) and not set(h.index)&set(K.ids)
    assert not set(h.parent)&set(K.h.parent)
    W.y=np.r_[K.y,h.truth.map(B.codes).to_numpy(int)]
    xx=[np.vstack((K.features['pair_corrected'][:N],v)) for v in b['x']]
    zz=[np.vstack((K.features['gr_peak'][:N],v)) for v in b['z']]
def role(k,spec):
    which,lev,tr,ca,cut,late=spec
    base=K.roles(k);s={}
    for name,add in [('train',tr),('cal',ca),('cut',cut)]:
        inc=h[which].eq(name)&(~h.delayed|bool(late))&bool(add)
        if k==30:
            inc&=(h.trigger+90<59215)&(h.bound_mjd<59215) if name=='train' else ((h.trigger>=59215)&(h.trigger+90<59580)&(h.bound_mjd<59580))
        if 31<=k<37:
            g=(h.field-max(0,k-32))%5
            inc&=g.ge(2) if name=='train' else g.eq(1)
        if k>=37:
            g=(np.floor(h.ra/72)-(k-37))%5
            inc&=g.ge(2) if name=='train' else g.eq(1)
        s[name]=np.r_[base[name],N+np.flatnonzero(inc)]
    s['test']=base['test']
    if k<5:s['test']=np.r_[s['test'],N+np.flatnonzero(h.role.eq('test')&(assign==k))]
    K.splitcheck([s[r] for r in ['train','cal','cut','test']])
    return s
def run_one(k):
    cfg={**SPEC,**(MORE if k<5 else {})};out={};log=[];models={};arrays={}
    base=K.roles(k);ix=base['test']
    saved=U.read(U.F/f'fold{k:02}.npz')
    ref=dict(zip(saved['keys'],saved['values']))
    for arm,setup in cfg.items():
        s=role(k,setup);tr=s['train'];lev=setup[1]
        for name,ids in s.items():arrays[arm+'_'+name]=ids
        key=(lev,tr.tobytes())
        if key not in models:
            if setup[2]:models[key]=W.learn(tr,xx[lev],zz[lev],K.seed(k))
            else:models[key]=joblib.load(U.M/f'fit{k:02}.joblib')['models'][0]
        order=np.r_[s['cal'],s['cut'],s['test']]
        # Additional test rows always share the same recovered inputs across training experiments.
        x=xx[lev][order].copy();z=zz[lev][order].copy()
        if lev==0:
            j=np.arange(len(order))>=len(s['cal'])+len(s['cut'])
            x[j]=xx[1][order[j]];z[j]=zz[1][order[j]]
        raw=W.G.heads(models[key],x,z,False)
        for pol,p in raw.items():
            name=pol+'__'+arm
            v,cf,rule=W.score(p,s)
            if arm=='baseline':np.testing.assert_allclose(v[:len(ix)],ref[pol],atol=1e-9,rtol=0)
            arrays[name+'_raw']=p;arrays[name+'_params']=np.r_[cf,rule['cut']]
            out[name]=v
            counts={f'additional_{q}':sum(s[q]>=N) for q in ['train','cal','cut']}
            log.append(dict(rep=k,key=name,**counts,**rule))
    U.write(D/f'f{k:02}.npz',keys=list(out),values=np.stack(list(out.values())),ix=ix,**arrays)
    pd.DataFrame(log).to_csv(D/f'f{k:02}.csv',index=False)
    if k<5 or k%5==4:print('Completed',k,flush=True)
def fit():
    D.mkdir(exist_ok=True)
    export();init()
    with ThreadPoolExecutor(2) as w:list(w.map(run_one,[*range(5),*range(30,42),*range(5,30)]))
    pd.concat([pd.read_csv(D/f'f{k:02}.csv') for k in range(42)]).to_csv(R/'thresholds.csv',index=False)
if __name__=='__main__':fit()

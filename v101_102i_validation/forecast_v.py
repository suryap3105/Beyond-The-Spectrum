"""Conditional measurement likelihood, calibration and a fold-local deferral safeguard."""
from base_v import *
import eig_i as old
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from scipy.special import softmax
from functools import lru_cache
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter('error',ConvergenceWarning)

def history(seen):
    # No hidden exposures or future photometry. Ratios preserve the observer bands.
    t0,b0,f0,e0=seen[0]
    rel=[t0,b0,np.log1p(f0/e0)/3.,np.log1p(len(seen)),np.log1p(seen[-1][0]-t0)/3.]
    for b in [0,1]:
        d=[r for r in seen if r[1]==b and r[2]>=3*r[3]]
        if not d:rel.extend([0.,0.,0.,0.,0.,0.]);continue
        t,_,f,e=d[-1]
        slope=0. if len(d)<2 else np.log(f/d[0][2])/(1+t-d[0][0])
        rel.extend([1.,np.log(f/f0),e/f,np.log(1+t-t0)/3.,np.clip(5*slope,-2,2),np.log1p(len(d))])
    rel.extend([rel[6]-rel[12],rel[9]-rel[15],rel[8]-rel[14]])
    return np.asarray(rel)
def design(h,t,b):
    past=h[:,1:];dt=t-h[:,0];lag=np.log1p(dt)/3
    closest=np.where(b==0,h[:,8],h[:,14])
    y=np.where(b==0,h[:,6],h[:,12])
    band=2*b-1.
    x=np.column_stack([past,band,lag,lag**2,lag-closest,(lag-closest)**2,y,y**2,y*lag,band*lag,band*h[:,17],band*h[:,1]])
    return x
def interaction(x,cls):
    # Modest regularization on class-specific brightness, slope, phase and color.
    u=np.column_stack([np.ones(len(x)),x[:,[0,3,5,8,11,14,16,19,20,22,24,27]]])
    return np.column_stack([x,u*(cls==1)[:,None],u*(cls==2)[:,None]])
def rawfit(x,y,w,n):
    clf=LogisticRegression(C=.20,solver='lbfgs',max_iter=700,tol=1.e-6)
    # A half-count at the weighted center for every outcome keeps unsupported bins finite.
    assert np.isin(y,np.arange(n)).all()
    center=np.average(x,axis=0,weights=w)
    clf.fit(np.vstack([x,np.tile(center,(n,1))]),np.r_[y,np.arange(n)],sample_weight=np.r_[w,np.full(n,.5)])
    assert np.array_equal(clf.classes_,np.arange(n))
    return np.column_stack([clf.intercept_,clf.coef_])
def dot(x,c):return x@c[:,1:].T+c[:,0]
def model(data,indices):
    mat,ts,bb,who,typ,out=data
    mask=np.isin(who,indices);h=mat[mask];c=typ[mask];v=out[mask];ids=who[mask]
    w=1/np.bincount(ids)[ids]
    p=rawfit(h[:,1:],c,w,3)
    x=design(h,ts[mask],bb[mask])
    q=rawfit(interaction(x,c),v,w,8)
    return p,q
def predict(h,t,b,coef):
    x=design(h,t,b);p=softmax(dot(h[:,1:],coef[0]),axis=1)
    q=np.stack([softmax(dot(interaction(x,np.full(len(h),j)),coef[1]),axis=1) for j in range(3)],axis=1)
    return p,q
def scores(p,q,cls,out,rate,alpha):
    pooled=(p[:,:,None]*q).sum(axis=1)
    chan=alpha*q+(1-alpha)*pooled[:,None,:]
    diff=np.log2(chan/pooled[:,None,:])
    expected=rate*np.sum(p[:,:,None]*chan*diff,axis=(1,2))
    actual=np.where(out>=0,diff[np.arange(len(out)),cls,out],0.)
    assert expected.min()>-1.e-8 and (expected<=-np.sum(p*np.log2(p),axis=1)+1e-7).all()
    return expected,actual

def past(a,sel,i,delay=0):
    return tuple(tuple(a[j,:4]) for j in sel if j<i and (j==0 or a[j,0]+delay<=a[i,0]) and np.isfinite(a[j,2]) and a[j,4]==0)
def yobs(a,i):
    return old.label(a[i],a[0,2]) if a[i,4]==0 and np.isfinite(a[i,2]) else -1
def training(h,Y,sp,curves):
    ids=np.load(R/'v102s/results/base.npz')['ids'][:len(h)]
    assert np.array_equal(ids,h.index)
    dense=joblib.load(R/'v102s/results/curves.joblib')[:len(h)];rows=[]
    for j,oid in enumerate(h.index):
        a=curves[oid][0] if sp[j] else np.column_stack([dense[j],np.zeros(len(dense[j]))])
        # Reference histories use identical 3- and 5-day scheduling rules. Repeated prefixes count once.
        used=set()
        for key in [MAIN,'d1g3c0']:
            sel=TH.choose(a,None,key)[0]
            for i in sel[2:]:
                if a[i,0]-a[0,0]<3 or yobs(a,i)<0:continue
                prev=past(a,sel,i)
                if len(prev)<2 or (prev,i) in used:continue
                used.add((prev,i));rows.append((history(prev),a[i,0],a[i,1],j,Y[j],yobs(a,i)))
    data=tuple(np.asarray(a) for a in zip(*rows))
    print('Observed measurement bins',np.bincount(data[-1],minlength=8));print('Training histories',len(rows),'contributing parents',len(set(data[3])),flush=True)
    return data
def panel(h,Y,sp,curves):
    # Exactly the previous I decisions, before consulting any newly evaluated arm.
    prev=A.csv('visits');sel={r.oid:np.fromstring(r.selected,dtype=int,sep=' ') for r in prev[prev.arm=='eig'].itertuples()}
    f=A.csv('offers');f=f[(f.arm=='eig')&(f.reason!='wait')].copy().reset_index(drop=True)
    buf=[];oldbits=[];ch=np.load(I/'channels.npz')
    for r in f.itertuples():
        a=curves[r.oid][0];j=h.index.get_loc(r.oid);k=h.fold.iloc[j]
        assert r.i in sel[r.oid]
        seen=past(a,sel[r.oid],r.i)
        assert len(seen)==r.delivered
        v=yobs(a,r.i)
        p=np.asarray([r.pIa,r.pII,r.pIbc]);q=ch[f'{k}_base'][r.cell]
        oldbits.append(np.log2(q[Y[j],v]/(p@q)[v]) if v>=0 else 0.)
        buf.append((history(seen),a[r.i,0],a[r.i,1],j,Y[j],v))
    f['parent_row']=[r[3] for r in buf];f['old_actual']=oldbits
    f['old_expected']=f.bits
    assert len(f)==2556 and np.isclose(f.groupby('oid').old_actual.mean().mean(),A.csv('realized').set_index('arm').at['eig','actual'])
    return f,tuple(np.asarray(a) for a in zip(*buf))
def reference_panel(h,Y,sp,curves):
    # Independent of all learned decisions. Only fixed five-day selected opportunities.
    rows=[]
    for j in np.flatnonzero(sp):
        a=curves[h.index[j]][0];sel=TH.choose(a,None,MAIN)[0]
        for i in sel[2:]:
            prev=past(a,sel,i)
            if len(prev)<2:continue
            anchor=TH.has_pair(prev)
            if not np.isfinite(anchor) or anchor-a[0,0]>30 or a[i,0]-anchor<5:continue
            rows.append((history(prev),a[i,0],a[i,1],j,Y[j],yobs(a,i)))
    return tuple(np.asarray(a) for a in zip(*rows))
def averages(ids,x):
    _,u=np.unique(ids,return_inverse=True)
    return np.bincount(u,weights=x)/np.bincount(u)
def interval(x,seed=111):
    return np.quantile(np.random.default_rng(seed).choice(x,(2000,len(x)),replace=True).mean(axis=1),[.025,.975])
def fit():
    lock();h,Y,sp,ref,s,curves,cost=parent_data()
    data=training(h,Y,sp,curves)
    f,(mat,t,b,idx,cls,v)=panel(h,Y,sp,curves)
    mh,mt,mb,mid,my,mv=reference_panel(h,Y,sp,curves)
    params={};audit=[];roles_log=[];alphas=[0.,.1,.25,.5,.75,1.]
    for k in range(5):
        tr,ca,th,ix=roles(h,k)
        assert not set(tr)&set(np.r_[ca,th,ix])
        params[f'p{k}'],params[f'q{k}']=full=model(data,tr)
        rates=sum(old.success(curves[h.index[j]][0]) for j in tr if sp[j])
        params[f'rate{k}']=rate=(rates[:,1]+5)/(rates.sum(1)+10)
        # Cross-fitted measurements from outer training parents only. No calibration, cutoff or outer test labels.
        # Seal a final training-only check split before cross-fitting the selector.
        gate=np.array([int(hashlib.sha256(('gate|'+str(h.parent.iloc[i])).encode()).hexdigest(),16)%4==0 for i in tr])
        learn=tr[~gate];guard=tr[gate];pieces=[]
        splits=StratifiedKFold(3,shuffle=True,random_state=722+k)
        for z,(train,valid) in enumerate(splits.split(learn,Y[learn])):
            fit=learn[train];val=learn[valid];ii=np.flatnonzero(np.isin(mid,val))
            assert not set(fit)&set(mid[ii]) and not set(learn)&set(guard)
            p0,q0=predict(mh[ii],mt[ii],mb[ii],model(data,fit))
            gain={alpha:scores(p0,q0,my[ii],mv[ii],np.ones(len(ii)),alpha)[1] for alpha in alphas}
            d=pd.DataFrame(gain);d['parent']=mid[ii];a=d.groupby('parent').mean()
            pieces.append(a)
            roles_log.append(dict(fold=k,inner=z,fit=len(fit),validation=len(val),n_offers=len(ii),n_parents=len(a),untouched=len(guard)))
        cross=pd.concat(pieces);assert cross.index.is_unique and set(cross.index)<=set(learn)
        alpha=float(cross.mean().idxmax())
        ii=np.flatnonzero(np.isin(mid,guard));p0,q0=predict(mh[ii],mt[ii],mb[ii],model(data,learn))
        test=averages(mid[ii],scores(p0,q0,my[ii],mv[ii],np.ones(len(ii)),alpha)[1])
        lo,hi=interval(test,k+71);safe=alpha>0 and lo>0
        params[f'alpha{k}']=alpha;params[f'safe{k}']=safe
        audit.append(dict(fold=k,alpha=alpha,n_select=len(cross),n_check=len(test),check_gain=test.mean(),lo=lo,hi=hi,allowed=safe))
        ii=np.flatnonzero(np.isin(idx,ix));p0,q0=predict(mat[ii],t[ii],b[ii],full)
        for tag,a in [('conditional',1.),('calibrated',alpha)]:
            exp,actual=scores(p0,q0,cls[ii],v[ii],rate[f.cell.to_numpy()[ii]],a)
            f.loc[ii,tag+'_actual']=actual;f.loc[ii,tag+'_expected']=exp
        print('fold',k,audit[-1],flush=True)
    np.savez_compressed(D/'params.npz',**params)
    table(audit,'deferral');table(roles_log,'inner_roles')
    q=f.groupby('oid')[[k+'_'+m for k in ['old','conditional','calibrated'] for m in ['expected','actual']]].mean()
    assert not q.isna().any().any() and len(q)==838
    table(q.reset_index(),'logscore_by_parent');logs=[]
    for k in ['old','conditional','calibrated']:
        x=q[k+'_actual'].to_numpy();d=x-q.old_actual.to_numpy()
        lo,hi=interval(x);dl,dh=interval(d)
        logs.append(dict(key=k,n=len(x),expected=q[k+'_expected'].mean(),observed=x.mean(),lo=lo,hi=hi,change=d.mean(),delta_lo=dl,delta_hi=dh))
    print(table(logs,'logscore').round(6).to_string(index=False))
if __name__=='__main__':fit()

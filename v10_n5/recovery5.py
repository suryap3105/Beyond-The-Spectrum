"""Nested residual learning confined to one unseen H fold at a time."""
from base5 import *
from observability5 import common,model
from scipy.optimize import minimize
from scipy.stats import rankdata
from scipy.special import expit,logit
BUD=(32,56)
METHOD=['H','evidence','residual','equal','conditional']
def lp(x):return logit(np.clip(x,.0001,.9999))
def hid(s):return int(hashlib.sha256(('role5-'+s).encode()).hexdigest()[:12],16)
def fit_delta(X,h,y,train,rng):
 # Penalized logistic offset. A single weight per parent even when duplicated by bootstrap.
 u=rng.choice(train,len(train)) if rng is not None else train
 if not len(u) or len(set(y[u]))<2:return np.zeros(len(y))
 mu=X[u].mean(0);sd=X[u].std(0).clip(.1);z=((X-mu)/sd).clip(-4,4)
 def obj(w):
  v=h[u]+z[u]@w
  return (np.logaddexp(0,v)-y[u]*v).sum()+2*w@w,z[u].T@(expit(v)-y[u])+4*w
 opt=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
 assert opt.success
 return (z@opt.x).clip(-3,3)
def choose(X,h,y,train,protect,folds,rng):
 # Use only inner held-out scores to trade recovery against displaced H successes.
 delta=np.zeros_like(h)
 for j in range(3):
  fit=train[(folds[train]!=j)&~protect[train]]
  test=train[folds[train]==j]
  delta[test]=fit_delta(X,h,y,fit,rng)[test]
 delta[protect]=0
 def value(a):
  total=0;truth=y[train]
  for b in BUD:
   before=rankcall(h[train],truth,b)
   after=rankcall((h+a*delta)[train],truth,b)
   total+=sum(after&truth)-sum(before&truth)-sum(before&~after&truth)
  return total
 return max([0.,.25,.5,1.,1.5],key=value)
def calib(s,y,idx):
 # Positive slope, shrink toward identity. Calibrator never feeds back into rank selection.
 x=s[idx];v=y[idx]*1.
 def loss(a):
  t=x*a[1]+a[0]
  return (np.logaddexp(0,t)-t*v).sum()+.25*a[0]**2+(a[1]-1)**2
 res=minimize(loss,[0.,1.],bounds=[(-12,12),(.02,6)],method='L-BFGS-B')
 assert res.success
 return res.x
def run(arm='full',iterations=20):
 roles=table(O/'roles.csv');sp=roles[(~roles.quality)&roles.role.isin(['cal','cut','crossfit','diagnostic'])].copy()
 ext=table(T/'roster.csv');old=table(O/'historical_H.csv.gz').index
 old=pd.read_csv(O/'historical_H.csv.gz').oid.unique()
 tr=roles[roles.quality&roles.role.eq('crossfit')]
 allx=pd.read_csv(T/'trajectories.csv.gz')
 a=allx[allx.arm==arm].set_index('oid')
 if arm=='full':
  a=pd.concat([a,table(T/'historical_features.csv.gz')])
  external=pd.Index(old).append(ext.index)
  he=pd.concat([pd.read_csv(O/'historical_H.csv.gz'),pd.read_csv(T/'H_external.csv.gz')])
 else:external=ext.index[:0]
 ids=sp.index.append(external);assert ids.is_unique
 n=len(ids);m=len(sp);f=sp.reindex(ids)
 A=a.loc[ids];observ=(A.nights.ge(2)&A.sn3.ge(2)).values
 train=a.loc[tr.index];idx=np.flatnonzero((train.nights>=2)&(train.sn3>=2))
 assert not tr.index.intersection(ids).size and not tr.shared_host.any()
 y=f.truth.eq('Ibc').values;fold=f.fold.fillna(-1).astype(int).values
 cross=f.role.eq('crossfit').values;cal=f.role.eq('cal').values;cut=f.role.eq('cut').values
 dev=cross|cal|cut;dummy=np.arange(n)>=m
 hh=table(P/'ledger.csv').reindex(ids);z=np.load(R/'v101_102j/frozen.npz')
 vi=pd.read_csv(R/'v101_102j/visits.csv').query("arm=='H'").set_index('oid').loc[sp.index]
 assert (vi.idx<0).equals(hh.loc[sp.index].H_p_Ibc.isna())
 hashid=np.array([hid(o) for o in ids]);outer=hashid%4;inner=hashid//4%3
 orig=hh.H_p_Ibc.values;hp=hh.H_p_Ia.values
 hscores=[];cuts=np.array([float(z['cut'+str(k)]) for k in range(5)])
 # No in-sample H replicas are used. For a given development parent exactly one score is valid.
 for k in range(5):
  mask=(fold[:m]==k)&(vi.idx.values>=0)
  np.testing.assert_allclose(orig[:m][mask],z['p'+str(k)][vi.idx.values[mask],2],atol=1e-7)
  if len(external):
   v=he[he.rotation.eq(k)].set_index('oid').loc[external]
   hscores.append(np.c_[v.Ibc,v.Ia])
  else:hscores.append(np.empty((0,2)))
 assert np.array_equal(orig[:m]>=cuts[fold[:m]],hh.H_call.values[:m])
 X=pd.concat([train,A]).reindex(columns=common)
 yy=np.r_[tr.y.values,np.full(n,-1)]
 data=[];log=[];params=[]
 for seed in range(iterations):
  rng=np.random.default_rng(82733+seed)
  pp=model(X,yy,rng.choice(idx,len(idx)),np.arange(len(tr),len(tr)+n),seed=139+seed,trees=80)
  cc=1-pp[:,0];env=pp[:,2]/np.maximum(cc,1.e-8)
  evidence=lp(pp[:,2]);evidence[~observ]=-12
  matrix=np.zeros((n,5));alphas=np.zeros(n);ex=[];pick=np.zeros(n)
  for k in range(5):
   ibc=np.r_[orig[:m],hscores[k][:,0]]
   ia=np.r_[hp[:m],hscores[k][:,1]]
   h=lp(np.nan_to_num(ibc,nan=.0001));h[np.isnan(ibc)]=-12
   keep=ibc>=cuts[k]
   features=np.c_[h,np.nan_to_num(ia,nan=.5),lp(cc),lp(env),np.sqrt(env*(1-env)),
     A.err.fillna(.6),A.peak_sd.fillna(20),A.pairs.fillna(0),np.log1p(A.n.fillna(0)),np.log1p(A.snr.fillna(0).clip(lower=0)),A.span.fillna(0),A.color.isna()]
   features=np.nan_to_num(features,nan=0,posinf=25,neginf=-25)
   for j in range(5):
    if j<4:
     te=(fold==k)&cross&(outer==j);trainmask=(fold==k)&cross&(outer!=j)
    else:
     te=(fold==k)&~cross;trainmask=(fold==k)&cross
    trn=np.flatnonzero(trainmask)
    assert not np.any(te&trainmask) and np.all(fold[trn]==k)
    alpha=choose(features,h,y,trn,keep,inner,rng)
    delta=fit_delta(features,h,y,trn[~keep[trn]],rng)
    delta[~observ]=0
    conditional=h+alpha*np.where(keep,0,delta)
    # H and conditional abstain together if H is unsupported.
    conditional[np.isnan(ibc)]=-12
    scores=np.c_[h,evidence,delta,.5*(h+evidence),conditional]
    scores[~observ,2]=-12
    matrix[te]=scores[te];alphas[te]=alpha
    log.append(dict(seed=seed,rotation=k,block=j,alpha=alpha,training=len(trn),train_Ibc=sum(y[trn]),held=sum(te)))
    if j==4:ex.append(scores[m:])
  if len(external):matrix[m:]=np.mean(ex,axis=0)
  # Pooled calibration and thresholds are for historical transfer only.
  # Raw OOF ranking does not consume their labels.
  out=pd.DataFrame(matrix,columns=METHOD)
  out['oid']=ids;out['seed']=seed;out['alpha']=alphas;out['CC']=cc;out['env']=env
  for method in METHOD:
   sc=out[method].values;w=calib(sc,y,cal);prob=expit(w[0]+w[1]*sc)
   out['p_'+method]=prob
   row=dict(seed=seed,method=method,intercept=w[0],slope=w[1],cal_n=sum(cal),cal_Ibc=sum(cal&y),cut_negative=sum(cut&~y))
   for b in BUD:
    neg=prob[cut&~y];lim=np.sort(neg)[::-1][len(neg)*b//1410]
    row['cut'+str(b)]=lim;out[method+str(b)]=prob>lim
   params.append(row)
  data.append(out)
  if seed%4==0:print(arm,seed,flush=True)
 prefix='' if arm=='full' else 'short_'
 write(pd.concat(data),prefix+'bootstrap_scores.csv.gz');write(log,prefix+'nested.csv');write(params,prefix+'thresholds.csv')
 data=pd.concat(data)
 mean=data.groupby('oid')[METHOD+['CC','env','alpha']].mean().loc[ids];mean['role']=f.role.fillna('historical');mean['rotation']=fold
 mean['H_p']=orig;mean['H_native']=hh.H_call
 mean['H_cut']=np.where(dummy,np.nan,cuts[fold])
 mean['H_distance']=mean.H_p-mean.H_cut
 mean['H_rotation_variance']=np.nan;mean['H_oof_count']=mean.H_p.notna().astype(int)
 if len(external):
  mean.loc[external,'H_rotation_variance']=np.var(np.stack(hscores)[:,:,0],axis=0)
  mean.loc[external,'H_p']=np.mean(np.stack(hscores)[:,:,0],axis=0)
  mean.loc[external,'H_oof_count']=np.isfinite(np.stack(hscores)[:,:,0]).sum(0)
 mean['H_percentile']=mean.groupby('role').H.rank(pct=True,method='average')
 mean['H_group']=np.select([mean.H_p.isna(),mean.H_distance.ge(0),mean.H_percentile.ge(.90)],['unsupported','selected','near'],'low')
 par=[]
 for method in METHOD:
  sc=mean[method].values;w=calib(sc,y,cal);prob=expit(w[0]+w[1]*sc);mean['p_'+method]=prob
  row=dict(method=method,intercept=w[0],slope=w[1])
  for b in BUD:
   neg=prob[cut&~y];lim=np.sort(neg)[::-1][len(neg)*b//1410];row['cut'+str(b)]=lim
   mean[method+str(b)]=prob>lim
  par.append(row)
 write(par,prefix+'frozen_cuts.csv')
 write(mean.reset_index(names='oid'),prefix+'residual_predictions.csv')
if __name__=='__main__':
 run()
 run('H',20)

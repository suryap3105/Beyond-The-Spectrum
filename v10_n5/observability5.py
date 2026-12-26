from base5 import *
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from scipy.special import xlogy
from scipy.stats import rankdata
from itertools import combinations
color='color first_color last_color err pairs precise peak_gr lag rest_C'.split()
one='n peak span rise fade width rise_t fade_t slope sig rms rise_rate fade_rate dm10 dm15 dm25'.split()
single=lambda b:[b+'_'+k for k in one]
common='n nights sn3 span snr peak frac_g rel_start rel_end'.split()+single('g')+single('r')+color
def model(x,y,tr,te,seed=873,trees=96):
 a=x.to_numpy(float);a[~np.isfinite(a)]=np.nan
 imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True).fit(a[tr])
 f=ExtraTreesClassifier(n_estimators=trees,max_features=.65,min_samples_leaf=4,class_weight='balanced',random_state=seed,n_jobs=1)
 f.fit(imp.transform(a[tr]),y[tr]);return f.predict_proba(imp.transform(a[te]))
def arms(q):
 return [('CC','Ia','CC'),('envelope','II','Ibc'),('Ibc','other','Ibc'),('normal','normal','Ibc'),('91bg','91bg','Ibc'),('Iax','Iax','Ibc'),('IIb_Ib','IIb','Ib'),('Ib_Ic','Ib','Ic'),('Ic_BL','Ic','Ic_BL')]
def stats(y,s):
 y=np.asarray(y,bool);s=np.array(s)
 out=dict(n=len(y),positives=y.sum(),negative=(~y).sum())
 if y.any() and not y.all():
  out.update(AUC=roc_auc_score(y,s),AP=average_precision_score(y,s))
  for b in (32,56):
   m=metrics(y,rankcall(s,y,b))
   for k in ('TP','FP','recall','precision083'):out[k+str(b)]=m[k]
 return out
def scores(q,task,a,b):
 if task=='CC':return q.truth!='Ia',q.CC
 if task=='envelope':return q.truth=='Ibc',q.envelope
 if b=='Ibc':return q.truth=='Ibc',q.Ibc
 return q.branch==b,q['sub']
def panel(q,a,b):
 def mask(k):
  if k=='other':return q.truth!='Ibc'
  if k=='CC':return q.truth!='Ia'
  return (q.truth==k)|(q.branch==k)
 return q[mask(a)|mask(b)]
def run():
 h=table(O/'roles.csv');q=h[h.role.eq('crossfit')].copy()
 t=q[~q.quality];y=q.y.to_numpy();sp=(~q.quality).to_numpy()
 z=pd.read_csv(T/'trajectories.csv.gz');details=[];rows=[]
 ledger=table(P/'ledger.csv').loc[t.index]
 for arm in 'ABCDE':
  rows.append(dict(panel='strict common',arm=arm,n=0,reason='no verified same-parent UV NIR spectra and ZTF sparse intersection'))
 for arm,history in [('D','full'),('E','H'),('H frozen','H')]:
  x=z[z.arm.eq(history)].set_index('oid').loc[q.index].copy()
  ok=((x.sn3>=2)&(x.nights>=2)).values
  methods={'gr':common,'g':single('g'),'r':single('r')} if arm!='H frozen' else {'gr':None}
  for band,cols in methods.items():
   w=t.copy()
   if cols is None:
    prob=ledger[['H_p_Ia','H_p_II','H_p_Ibc']].to_numpy();supported=np.isfinite(prob).all(1)
   else:
    xx=x.reindex(columns=cols)
    if band!='gr':oknow=x[band+'_n'].ge(2).values&ok
    else:oknow=ok
    prob=model(xx,y,np.flatnonzero(~sp&oknow),np.flatnonzero(sp))
    supported=oknow[sp].copy()
    if arm=='E':supported&=ledger.H_p_Ibc.notna().values
   w['CC']=1-prob[:,0];w['envelope']=prob[:,2]/np.maximum(w.CC,1e-10);w['Ibc']=prob[:,2]
   w['top']=(prob[:,2]>np.max(prob[:,:2],axis=1))&supported
   w['supported']=supported;w.loc[~supported,['CC','envelope','Ibc']]=-1
   w['arm']=arm;w['bands']=band
   for task,a,b in arms(w):
    sub=b in ['Ib','Ic','Ic_BL']
    if sub and cols is None:continue
    if sub:
     train=(~sp)&oknow&q.branch.isin([a,b]).values
     w['sub']=model(xx,q.branch.eq(b).astype(int).values,np.flatnonzero(train),np.flatnonzero(sp))[:,1]
     w.loc[~supported,'sub']=-1
     w[task]=w['sub']
    u=panel(w,a,b)
    target,s=scores(u,task,a,b)
    v=u.envelope[(u.truth!='Ia')&u.supported]
    rows.append(dict(panel='ZTF parallel',task=task,arm=arm,bands=band,supported=u.supported.sum(),entropy_nats=(-xlogy(v,v)-xlogy(1-v,1-v)).mean(),
     top_Ibc=u[u.truth=='Ibc'].top.sum(),**stats(target,s)))
   details.append(w.reset_index())
 a=pd.DataFrame(rows);f=pd.concat(details);write(f,'arm_scores.csv.gz')
 write(a[a.bands.eq('gr')|a.bands.isna()],'observability_ceiling.csv')
 print(a.query("task in ['Ibc','envelope','CC'] and bands=='gr'")[['arm','task','positives','negative','AUC','AP','TP32','FP32','TP56','FP56','top_Ibc']].round(3).to_string(index=False))
 dif=[]
 for task,l,r in arms(t):
  p=[panel(f[(f.arm==arm)&(f.bands=='gr')],l,r).set_index('oid') for arm in 'DE']
  assert p[0].index.equals(p[1].index)
  y,s=scores(p[0].assign(sub=p[0].get(task,np.nan)),task,l,r);_,s2=scores(p[1].assign(sub=p[1].get(task,np.nan)),task,l,r)
  x,y1=[stats(y,v) for v in [s,s2]]
  # Bootstrap the paired *scores*, conditional on the training sample.
  rng=np.random.default_rng(652);idx=[np.where(y==k)[0] for k in [0,1]];delta=[]
  if min(map(len,idx)):
   for j in range(300):
    ix=np.r_[tuple(rng.choice(k,len(k)) for k in idx)]
    yy=y.values[ix]
    def ap(v):
     z=v.values[ix];order=np.argsort(-z);end=np.r_[np.diff(z[order])!=0,True]
     tp=np.cumsum(yy[order])[end]
     return np.sum(np.diff(np.r_[0,tp])*tp/(np.flatnonzero(end)+1))/tp[-1]
    delta.append(ap(s)-ap(s2))
   dif.append(dict(task=task,n=len(y),AP_low=np.quantile(delta,.025),AP_high=np.quantile(delta,.975),**{k:x[k]-y1[k] for k in ['AP','AUC','recall32','recall56']}))
 write(dif,'paired_masking.csv')
 more=yse()
 for band in ['gri+NIR','UV+optical+NIR','UV+optical+NIR+spec']:more.append(dict(panel='strict common',bands=band,n=0,reason='no common histories'))
 write(pd.concat([a[a.bands.notna()&(a.arm!='H frozen')],pd.DataFrame(more)]),'wavelength_ablation.csv')
def yse():
 from bands5 import replay
 return replay(stats)
if __name__=='__main__':run()

"""Tail comparisons within a single frozen, unseen H rotation. No error tags or grid posteriors."""
from core6 import *
from sklearn.tree import DecisionTreeClassifier
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
sys.path.insert(0,str(D))
from observability5 import common,model
names=['H','CC','envelope','logistic','balanced','tree','tail_pairs','partial_AUC','constrained','rank_fusion','prob_fusion','nested','guard']
def member(o):return int(hashlib.sha256(('V10n6-'+o).encode()).hexdigest()[:8],16)
def fit(Z,y,off,w,l2):
 # Ridge logistic with fixed H offset. Bounded Newton steps for small groups.
 if not len(y):return np.zeros(Z.shape[1])
 beta=np.zeros(Z.shape[1]);I=np.eye(len(beta))*l2
 for _ in range(10):
  p=expit(Z@beta+off)
  zb=Z.T*(p*(1-p)*w)
  step=np.linalg.solve(zb@Z+I,Z.T@((p-y)*w)+l2*beta)
  beta-=step/max(1,np.linalg.norm(step)/1.5)
  if step@step<1.e-11:break
 return beta
def quantile(h,tr):
 vals=np.sort(h[tr]);return (np.searchsorted(vals,h,side='right')+.5)/(len(vals)+1)
def propose(x,h,cc,env,obs,y,train,tgt,rng):
 # Labels used only on training rows. Ties in ranks depend only on training scores.
 a=np.r_[train,tgt];m=len(train);q=np.arange(m);b=np.arange(m,len(a))
 y=y[train].astype(float);u=h[a];cc=cc[a];env=env[a];x=x[a]
 z=np.c_[qlog(cc),qlog(env),x]
 z=((z-z[q].mean(0))/np.maximum(z[q].std(0),.1)).clip(-4,4)
 v=np.c_[z,np.ones(len(z))]
 rel=quantile(u,q);p=cc*env
 region=np.select([rel>=.96,rel>=.85,(cc>.55)&(env<.35)],['R1','R2','R4'],'R3')
 delta=np.zeros((len(a),len(names)))
 delta[:,1:3]=z[:,:2]
 pos=q[y==1];neg=q[y==0]
 if len(pos) and len(neg):
  weights=rng.exponential(1.,size=m)
  balanced=weights*np.where(y,m/(2*len(pos)),m/(2*len(neg)))
  for col,w in [(3,weights),(4,balanced)]:
   delta[:,col]=v@fit(v[q],y,u[q],w,6.)
  t=DecisionTreeClassifier(max_depth=2,min_samples_leaf=12,random_state=547)
  t.fit(z[q],y,sample_weight=balanced)
  delta[:,5]=qlog(t.predict_proba(z)[:,1].clip(.05,.95))
  def pair(score,width,strength):
   top=neg[np.argsort(-score[neg],kind='stable')[:max(2,int(np.ceil(len(neg)*width)))]]
   i=np.repeat(pos,len(top));j=np.tile(top,len(pos))
   w=weights[i]*weights[j]
   return z@fit(z[i]-z[j],np.ones(len(i)),u[i]-u[j],w*len(w)/max(w.sum(),.01),strength)
  delta[:,6]=pair(u,56/1410,15.)
  trial=u.copy()
  for _ in range(3):
   d=.5*(pair(trial,32/1410,25.)+pair(trial,56/1410,25.))
   trial=.5*(trial+u+d)
  delta[:,7]=trial-u
  # H-reference score with limited downward movement in R1 and at sparse weak support.
  delta[:,8]=np.maximum(.5*(delta[:,6]+delta[:,3]),np.where((rel>=.96)|~obs[a],0,-.25))
  delta[:,9]=qlog(quantile(p,q))-qlog(rel)
  def platt(s):
   w=np.c_[np.ones(len(s)),s]
   params=fit(w[q],y,u[q]*0,np.ones(m),1.)
   return expit(params[0]+max(0,params[1])*s)
  ph=platt(u);pe=platt(qlog(p))
  delta[:,10]=qlog((ph+pe)/2)-qlog(ph)
 delta=np.clip(delta,-3.,3.)
 delta[~obs[a]]=0
 return delta[b],region[b]
def tuning(h,y,d):
 # Optimize on the inner predictions only. Disallow any gain that costs an H success.
 choices=np.array([0.,.25,.5,1.])
 yy=y.astype(bool);neg=~yy
 scores=h[:,None,None]+d[:,1:11,None]*choices
 c=np.sort(scores[neg],axis=0)[::-1]
 gain=np.zeros((10,len(choices)));good=np.ones_like(gain,dtype=bool)
 for budget,wt in [(32,3),(56,1)]:
  h0=rankcall(h,yy,budget)
  sel=scores>c[sum(neg)*budget//1410]
  lost=(~sel&(yy&h0)[:,None,None]).sum(0)
  tp=(sel&yy[:,None,None]).sum(0)
  fp=sel[neg].sum(0)
  good&=(lost==0)&(fp<=sum(neg&h0))
  gain+=wt*(tp-sum(h0&yy))
 gain[~good]=-1e5
 arg=gain.argmax(1);selected=np.argmax(gain.max(1))+1 if gain.max()>0 else 0
 return np.r_[0.,choices[arg],0.,0.],selected
def learn(repeats=20):
 roles=table(V/'roles.csv')
 sparse=roles[~roles.quality&roles.role.isin(['cal','cut','crossfit'])];dense=roles[roles.quality&roles.role.eq('crossfit')]
 assert not sparse.shared_host.any() and not dense.shared_host.any()
 dev=table(V/'H_oof.csv').loc[sparse.index]
 archive=pd.concat([pd.read_csv(V/'historical_H.csv.gz'),pd.read_csv(T/'H_external.csv.gz')])
 ext=pd.Index(archive.oid.unique());ids=sparse.index.append(ext);assert ids.is_unique
 sroles=sparse.reindex(ids);f=sroles.fold.fillna(-1).values;yt=sroles.truth.eq('Ibc').values
 q=sroles.role.eq('crossfit').values;test=f<0;n=len(ids)
 z=pd.read_csv(T/'trajectories.csv.gz').query("arm=='full'").set_index('oid')
 z=pd.concat([z,table(T/'historical_features.csv.gz')])
 a=z.loc[ids];train=z.loc[dense.index]
 tr=np.flatnonzero((train.sn3>=2)&(train.nights>=2))
 X=pd.concat([train,a]).reindex(columns=common);yy=np.r_[dense.y.values,np.full(n,-1)]
 obs=((a.sn3>=2)&(a.nights>=2)).values
 hashid=np.array([member(o) for o in ids]);outer=hashid%4;inner=(hashid//4)%3
 old=table(V/'residual_predictions.csv').loc[ids,'H'].values
 harchive=np.array([archive[archive.rotation==k].set_index('oid').loc[ext,'Ibc'].values for k in range(5)])
 cuts=np.array([float(np.load(R/'v101_102j/frozen.npz')['cut'+str(k)]) for k in range(5)])
 hi=np.r_[dev.score.values,np.full(len(ext),np.nan)]
 aux=np.c_[np.log1p(a.n),np.log1p(a.span),np.log1p(a.snr.clip(lower=0)),a.color.fillna(0),a.color.isna(),a.err.fillna(.6),a.peak_sd.fillna(20),a.pairs.fillna(0),a.r_fade.fillna(0),a.r_dm15.isna()]
 aux=np.nan_to_num(aux,nan=0,posinf=30,neginf=-30)
 region=np.full(n,'NA',dtype='U3')
 rows=[];logs=[];raw=[]
 log=sroles[['role','fold','parent']].copy();log['outer']=outer;log['inner']=inner
 log['role']=log.role.fillna('external')
 save(log.reset_index(names='oid'),'partitions.csv')
 save(dense.iloc[tr][['parent','fold']].reset_index(),'dense_parents.csv')
 save(X.reset_index(names='oid'),'static_inputs.csv.gz')
 save(pd.DataFrame(aux,index=ids,columns='logn logspan logsnr colour missing_colour colour_err phase_sd pairs fade missing_dm15'.split()).reset_index(names='oid'),'residual_inputs.csv.gz')
 for rep in range(repeats):
  seed=661020+rep;rng=np.random.default_rng(seed)
  sample=rng.choice(tr,len(tr));raw.append(sample)
  prob=model(X,yy,sample,np.arange(len(train),len(X)),seed=seed,trees=80)
  cc=1-prob[:,0];env=(prob[:,2]/np.maximum(1.e-9,cc)).clip(0,1)
  x=np.c_[aux,np.sqrt(cc*(1-cc)),np.sqrt(env*(1-env))]
  matrix=np.zeros((n,len(names)));deltas=np.zeros((n,10));fixed=np.zeros((n,10))
  for k in range(5):
   hi[test]=harchive[k];supported=obs&np.isfinite(hi)
   h=np.where(np.isfinite(hi),logit(hi.clip(.0001,.9999)),-12)
   for j in range(5):
    outertrain=q&(f==k)
    if j<4:
     mask=outertrain&(outer!=j);tgt=np.flatnonzero(outertrain&(outer==j))
    else:
     mask=outertrain;tgt=np.flatnonzero(((f==k)&~q)|test)
    trainid=np.flatnonzero(mask)
    assert not np.intersect1d(trainid,tgt).size and np.all(f[trainid]==k)
    v=np.zeros((len(trainid),len(names)))
    for b in range(3):
     ii=inner[trainid]==b
     v[ii]=propose(x,h,cc,env,supported,yt,trainid[~ii],trainid[ii],rng)[0]
    coeff,m=tuning(h[trainid],yt[trainid],v)
    d,reg=propose(x,h,cc,env,supported,yt,trainid,tgt,rng)
    joint=d*coeff
    joint[:,11]=joint[:,m]
    # Monotone boost only. Suppress an intervention when the base model already alerts.
    joint[:,12]=np.where((hi[tgt]>=cuts[k])|~supported[tgt],0,np.maximum(0,joint[:,11]))
    w=np.where(test[tgt],.2,1.)[:,None]
    matrix[tgt]+=w*(h[tgt,None]+joint)
    deltas[tgt]+=w*d[:,1:11]
    fixed[tgt]+=w*(h[tgt,None]+.5*d[:,1:11])
    region[tgt[~test[tgt]]]=reg[~test[tgt]]
    logs.append(dict(seed=seed,rotation=k,block=j,n=len(trainid),pos=sum(yt[trainid]),choice=names[m],**dict(zip(names[1:11],coeff[1:11]))))
  np.testing.assert_allclose(matrix[:,0],old,atol=2.e-7)
  u=pd.DataFrame(matrix,columns=names)
  u['seed']=seed;u['oid']=ids;u['CC_raw']=cc;u['env_raw']=env;u['region']=region;u['evidence']=logit(prob[:,2].clip(.0001,.9999))
  for i,method in enumerate(names[1:11]):
   u['raw_'+method]=deltas[:,i];u['half_'+method]=fixed[:,i]
  rows.append(u)
  if rep%4==0:print('repetitions',rep+1,flush=True)
 save(pd.concat(rows),'scores.csv.gz');save(logs,'training.csv')
 save(pd.DataFrame(raw,index=np.arange(repeats)+661020).reset_index(names='seed'),'sample_indices.csv.gz')
if __name__=='__main__':
 lock('fit_protocol',[W/'design.md',W/'tail6.py',W/'core6.py',D/'observability5.py',V/'roles.csv',V/'H_oof.csv',V/'historical_H.csv.gz',T/'H_external.csv.gz',T/'trajectories.csv.gz',T/'historical_features.csv.gz'])
 learn()

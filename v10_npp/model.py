"""Frozen V10.N anchors. A partially pooled subtype likelihood correction, no subtype veto."""
from build import *
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.covariance import LedoitWolf
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
import hashlib
fields=['peak','span','g_rise','r_rise','g_fade','r_fade','g_width','r_width','g_slope','r_slope','g_rms','r_rms',
        'g_rise_rate','r_rise_rate','g_fade_rate','r_fade_rate','peak_gr','lag','color','first_color','last_color',
        'dc_rate','slope_gr','rel_start','rel_end']
def mixture(f,y,tag,tr):
 # Regularized shared covariance. A child with no training data uses its family mean and a small prior.
 m=f[fields].to_numpy(dtype=float);m[~np.isfinite(m)]=np.nan
 z=SimpleImputer(strategy='median').fit(m[tr]).transform(m)
 z=StandardScaler().fit(z[tr]).transform(z).clip(-4,4)
 yy=y[tr];u=z[tr];parents=np.array([u[yy==i].mean(0) for i in range(3)])
 cov=LedoitWolf().fit(u-parents[yy]).covariance_
 precision=np.linalg.inv(cov+.35*np.eye(len(cov)))
 def loglike(mus):return -.5*cdist(z,mus,metric='mahalanobis',VI=precision)**2/cfg['temperature']
 null=loglike(parents)
 logchild=[];pri=[];count=[]
 for i,group in enumerate(groups):
  sizes=[];mus=[]
  for k in group:
   child=u[tag[tr]==k];n=len(child);sizes.append(n)
   mus.append((child.sum(0)+cfg['shrinkage']*parents[i])/(n+cfg['shrinkage']))
  assert sum(sizes)==sum(yy==i)
  p=(np.array(sizes)+.5)/(sum(sizes)+.5*len(group));pri.extend(p);count.extend(sizes)
  logchild.append(loglike(np.array(mus))+np.log(p))
 mix=np.column_stack([logsumexp(g,axis=1) for g in logchild])
 conditional=np.column_stack([softmax(g,axis=1) for g in logchild])
 # Multiplication of a fixed discriminative anchor by the tempered mixture-to-parent density ratio.
 delta=(mix-null)*cfg['subtype_strength']
 # Least favourable alternative at each prefix. Do not sum cumulative scores across checkpoints.
 return delta,conditional,np.array(pri),count
def protect(h):
 g=table(P/'results/host_context.csv').loc[h.index]
 repeat=g.galaxy.notna()&g.galaxy.duplicated(False)
 return repeat.to_numpy()
def fit(extra=None):
 h,Y,sp,ids=data()
 a=table(O/'taxonomy.csv').loc[h.index]
 f=joblib.load(O/'views.joblib')
 if 'object_id' in f:f['oid']=f.oid.fillna(f.object_id)
 if extra is not None:f=pd.concat([f,extra],ignore_index=True)
 dev=f.phase.ne('external').to_numpy()
 ix=h.index.get_indexer(f.oid)
 assert (ix[~dev]==-1).all() and (ix[dev]>=0).all()
 final=f.day.eq(90)&f.kind.isin(['stream','dense'])
 final_ix=f[final].reset_index().set_index('oid').loc[h.index]['index'].values
 raw=pd.read_csv(N/'features.csv').query("arm=='initial'").set_index('oid').loc[h.index]
 cols=[c for c in raw if c!='arm' and not c.startswith(('student','ssl'))]
 ll=pd.read_csv(N/'likelihoods.csv').query("arm=='initial'").set_index('oid').loc[h.index]
 v=pd.concat([raw[cols],f.reindex(columns=cols)],ignore_index=True)
 ell=centered(np.vstack([ll[['ell_Ia','ell_II','ell_Ibc']],f[['ll0','ll1','ll2']]])/
        np.sqrt(np.maximum(1,v.n.values[:,None]/4))).clip(-8,8)
 ref=table(P/'results/ledger.csv').loc[ids]
 correct=a.eligible.to_numpy()&~protect(h)
 g=table(N/'hosts.csv').loc[h.index]
 records=[];counts=[]
 for k in range(5):
  tr,ca,th,te=roles(k,h);seed=cfg['seed']+k
  ca=ca[sp[ca]];th=th[sp[th]];te=te[sp[te]]
  assert len(set(np.r_[tr,ca,th,te]))==sum(map(len,[tr,ca,th,te]))
  prior=(np.bincount(Y[tr[sp[tr]]],minlength=3)+1.)/(sp[tr].sum()+3)
  x=matrix(v,cols,tr);tree=ratio_forest(x,Y,tr,seed)
  pair,_=class_rank(np.c_[x,ell],Y,h.subtype.values,tr,seed)
  rank=centered(np.c_[-pair[:,0],-pair[:,1],np.zeros(len(pair))])
  parts=[tree,ell,rank]
  prob,_=calibrate(parts,ca,Y,prior)
  # Recreate old reference and hold its threshold fixed for the direct 41-case intervention.
  gt=tr[g.active.values[tr]]
  host=ratio_forest(matrix(g,['gr','ri','rmag','radius','offset','sb','z'],gt),Y,gt,seed)
  host*=np.where(g.active,g.confidence.fillna(0),0)[:,None]
  fullhost=np.vstack([host,host[ix]*dev[:,None]])
  fusion,_=calibrate(parts+[fullhost],ca,Y,prior)
  np.testing.assert_allclose(fusion[len(h)+final_ix[te],2],ref.loc[h.index[te]].p_Ibc,atol=2e-6)
  np.testing.assert_allclose(prob[len(h)+final_ix[te],2],ref.loc[h.index[te]].full_joint_p_Ibc,atol=2e-6)
  train=tr[correct[tr]]
  d,within,cp,n=mixture(f,Y[ix],a.branch.to_numpy()[ix],final_ix[train])
  counts.append(dict(fold=k,**dict(zip(labels,n))))
  base=prob[len(h):];old=fusion[len(h):]
  enriched=softmax(np.log(base)+d,axis=1)
  intervention=softmax(np.log(old)+d,axis=1)
  subtype_post=within*enriched[:,[family[s] for s in labels]]
  assert np.allclose(subtype_post.sum(1),1.)
  for j in range(3):
   assert np.allclose(subtype_post[:,[family[s]==j for s in labels]].sum(1),enriched[:,j])
  pick=np.isin(ix,np.r_[te,th])|~dev
  q=f.loc[pick,['oid','kind','phase','day','n','span']].copy()
  q['rotation']=k;q['role']=np.select([~dev[pick],np.isin(ix[pick],th)],['external','threshold'],'evaluation')
  for key,val in [('broad',base),('sub',enriched),('fusion',old),('counter',intervention)]:
   for j,cl in enumerate(['Ia','II','Ibc']):q[key+'_'+cl]=val[pick,j]
  for i,key in enumerate(labels):q['child_'+key]=subtype_post[pick,i]
  for b in cfg['budget']:
   q['static'+str(b)]=cutoff(prob[th,2],Y[th],b/1410)
   q['fusion_cut'+str(b)]=cutoff(fusion[th,2],Y[th],b/1410)
  # Posterior odds divided by training prior odds give a plug-in density ratio.
  normal=np.array([labels.index(s) for s in ('normal','Ia_unspecified','Ia_other')])
  pec=np.array([labels.index(s) for s in ('91bg','Iax','00cx')])
  for name,idx in [('ordinary',normal),('peculiar',pec)]:
   q['lr_'+name]=np.log(enriched[pick,2]/subtype_post[pick][:,idx].sum(1)*prior[0]*cp[idx].sum()/prior[2])
  q['lr_II']=np.log(enriched[pick,2]/enriched[pick,1]*prior[1]/prior[2])
  q['lr']=q[['lr_ordinary','lr_peculiar','lr_II']].min(axis=1)
  for label in ['Ia','II','Ibc']:q['adjust_'+label]=d[pick,['Ia','II','Ibc'].index(label)]
  records.append(q)
  print('Rotation',k,flush=True)
 scores=pd.concat(records,ignore_index=True)
 if extra is None:
  write(scores,'scores.csv.gz');write(pd.DataFrame(counts),'training_support.csv')
 else:
  old=pd.read_csv(O/'scores.csv.gz')
  assert np.allclose(old.sub_Ibc,scores[scores.role!='external'].sub_Ibc,atol=1.e-7)
  write(scores[scores.role=='external'],'external_rotations.csv.gz')
 return scores
if __name__=='__main__':fit()

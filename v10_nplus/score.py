from nplus_common import *
from scipy.special import softmax

def run():
 h,Y,sp,ids=data();table=joblib.load(out/'frames.joblib');n=len(h)
 raw=pd.read_csv(B/'features.csv').query("arm=='initial'").set_index('oid').loc[h.index]
 names=[c for c in raw if c!='arm' and not c.startswith(('ssl','student'))]
 a=pd.concat([raw[names],table.reindex(columns=names)],ignore_index=True)
 ll=pd.read_csv(B/'likelihoods.csv').query("arm=='initial'").set_index('oid').loc[h.index]
 phys=centered(np.vstack([ll[['ell_Ia','ell_II','ell_Ibc']],table[['ll0','ll1','ll2']]])/
                np.sqrt(np.maximum(1,a.n.values[:,None]/4))).clip(-8,8)
 g=pd.read_csv(B/'hosts.csv',index_col=0).loc[h.index]
 assert not g.loc[g.active,'galaxy'].duplicated().any()
 ref=pd.read_csv(J/'redshift.csv',index_col='oid').reindex(h.index)
 zr=ref.z.where(ref.matched.eq(True)&ref.z.between(.001,.35)).fillna(g.z)
 env=pd.concat([g,g.assign(z=np.nan),g.assign(z=zr)],ignore_index=True)
 lookup=h.index.get_indexer(table.oid);index=np.r_[np.arange(n),lookup]
 saved=np.load(B/'estimates.npz')
 calls=[];weights=[]
 for k in range(5):
  tr,ca,th,te=roles(k,h)
  ca=ca[sp[ca]];th=th[sp[th]];te=te[sp[te]]
  assert not set(tr)&set(te) and not set(ca)&set(te) and not set(th)&set(te)
  prior=(np.bincount(Y[tr[sp[tr]]],minlength=3)+1.)/(sp[tr].sum()+3)
  seed=P['seed']+k
  x=matrix(a,names,tr)
  tree=ratio_forest(x,Y,tr,seed)
  pair,_=class_rank(np.c_[x,phys],Y,h.subtype.values,tr,seed)
  rank=centered(np.c_[-pair[:,0],-pair[:,1],np.zeros(len(pair))])
  components=[tree,phys,rank]
  train=tr[g.active.values[tr]]
  host=ratio_forest(matrix(env,['gr','ri','rmag','radius','offset','sb','z'],train),Y,train,seed)
  host*=np.where(env.active,env.confidence.fillna(0),0)[:,None]
  active=np.isin(lookup,te);take=n+np.flatnonzero(active)
  for key,parts in [('joint',components),('fusion',components+[host[index]])]:
   probs,w=calibrate(parts,ca,Y,prior)
   np.testing.assert_allclose(probs[te],saved[key][te,:3],atol=2.e-6)
   q=dict(oid=table.oid[active].to_numpy(),view=take-n,scale=table.scale[active].to_numpy(),model=key,
          p_Ia=probs[take,0],p_II=probs[take,1],p_Ibc=probs[take,2],fold=k)
   for budget in cfg['budgets']:
    q['cut'+str(budget)]=cutoff(probs[th,2],Y[th],budget/1410)
   if key=='fusion':
    # Interventions at fixed coefficients, priors and threshold.
    logits=np.log(probs[take].clip(1e-20))-w[-1]*host[index[take]]
    q.update(silence_host=softmax(logits,1)[:,2],
       mask_z=softmax(logits+w[-1]*host[index[take]+n],1)[:,2],
       audit_z=softmax(logits+w[-1]*host[index[take]+2*n],1)[:,2])
    aa=~g.active.to_numpy()[index[take]]
    np.testing.assert_allclose(q['silence_host'][aa],q['p_Ibc'][aa],atol=1e-10)
   calls.append(pd.DataFrame(q))
   weights.append(dict(model=key,fold=k,ncal=len(ca),nth=len(th),cut32=q['cut32'],cut56=q['cut56'],
                         **{'coef'+str(i):x for i,x in enumerate(w)}))
  print('Rotation',k,flush=True)
 q=pd.concat(calls,ignore_index=True)
 write(pd.DataFrame(weights),'thresholds.csv')
 vis=pd.read_csv(out/'visits.csv.gz')
 a=vis.merge(q,on=['oid','view'],validate='many_to_many')
 assert len(a)==2*len(vis)
 refs=scores()
 for arm,pre in [('H0',''),('F','full_')]:
  for key in ('joint','fusion'):
   r=a.query("arm==@arm and model==@key and day==90").set_index('oid').loc[ids]
   old=refs[pre+key].loc[ids]
   print('Reference',arm,key,'max score diff',max(abs(r.p_Ibc-old.p_Ibc)))
   np.testing.assert_array_equal(r.p_Ibc>=r.cut56,old.decision==2)
   np.testing.assert_allclose(r.p_Ibc,old.p_Ibc,atol=2e-6)
 write(q,'scores.csv.gz')
if __name__=='__main__':run()

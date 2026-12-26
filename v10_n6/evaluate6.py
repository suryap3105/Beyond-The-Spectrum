from core6 import *
from tail6 import names
from scipy.stats import binomtest,rankdata
from recovery5 import calib
from itertools import combinations
from sklearn.metrics import roc_auc_score,average_precision_score
def prepare():
 rep=pd.read_csv(O/'scores.csv.gz')
 assert len(rep.seed.unique())==20 and not rep.duplicated(['oid','seed']).any()
 m=rep.groupby('oid',sort=False).mean(numeric_only=True)
 methods=names+[k for k in m if k.startswith('half_')]
 part=table(O/'partitions.csv').loc[m.index]
 r=table(V/'roles.csv').reindex(m.index)
 cal=part.role.eq('cal').values;cut=part.role.eq('cut').values;truth=r.truth.eq('Ibc').values
 labels=truth&cal;neg=cut&~truth
 assert labels.sum()==9 and neg.sum()==295
 pars=[];repout=[]
 def estimate(frame,run):
  out=frame[methods+['CC_raw','env_raw','evidence']].copy()
  for k in methods:
   score=out[k].values
   w=calib(score,truth,cal);p=expit(w[0]+w[1]*score)
   pars.append(dict(seed=run,method=k,intercept=w[0],slope=w[1],**{'cut'+str(b):np.sort(p[neg])[::-1][neg.sum()*b//1410] for b in BUD},zero=p[neg].max()))
   out['p_'+k]=p
   for b in BUD:out[k+str(b)]=p>pars[-1]['cut'+str(b)]
  out['seed']=run
  return out
 mean=estimate(m,-1)
 for seed,t in rep.groupby('seed'):
  u=estimate(t.set_index('oid').loc[m.index],seed)
  repout.append(u[sum(([k+'32',k+'56'] for k in names),[])+['seed']].reset_index())
 save(mean.reset_index(),'calibrated.csv.gz');save(pars,'cutoffs.csv');save(pd.concat(repout),'repeat_calls.csv.gz')
 lock('prescore',[W/'evaluate6.py',W/'tail6.py',O/'scores.csv.gz',O/'partitions.csv',O/'calibrated.csv.gz',O/'cutoffs.csv',O/'training.csv',O/'fit_protocol.json'])
def evaluate():
 mean=table(O/'calibrated.csv.gz');rep=pd.read_csv(O/'scores.csv.gz');dec=pd.read_csv(O/'repeat_calls.csv.gz')
 cut=table(O/'cutoffs.csv');pars=cut[cut.index==-1].set_index('method')
 methods=list(pars.index)
 dev=base();new=table(T/'outcomes.csv')
 sets={'OOF':dev,'chronological':table(Q/'panel.csv'),'enriched':table(Q/'sensitivity/panel.csv'),'later':new[new.truth.isin(['Ia','Ibc','II'])]}
 rows=[];moves=[];st=[];stab=[];summ=[];cal=[];shifts=[];recs=[];subperf=[]
 for panel,q in sets.items():
  idx=q.index;m=mean.loc[idx];y=q.truth.eq('Ibc').values;n=len(q)
  def array(f):return f.set_index(['seed','oid']).loc[pd.MultiIndex.from_product([sorted(rep.seed.unique()),idx])]
  rr=array(rep);dd=array(dec);seeds=sorted(rep.seed.unique())
  h=m.H.values
  def matrix(k):return rr[k].values.reshape(20,n)
  if panel=='OOF':
   native=q.H_native.values.astype(bool)
   case=table(O/'miss34.csv')
   audit=case[['parent','branch','evidence_state','negative_rank','n','span','colour_count','CC','env','H_p','H_reclaimed']].copy()
   audit['region']=rr.loc[seeds[0],'region'].reindex(audit.index)
  for b in BUD:
   rank=rankcall(h,y,b);frozen=m['H'+str(b)].values
   for method in methods:
    v=m[method].values
    sel=rankcall(v,y,b);fix=m[method+str(b)].values
    for rule,call,ref in [('rank',sel,rank),('fixed',fix,frozen)]:
     r=counts(y,call,ref)
     rows.append(dict(panel=panel,method=method,budget=b,rule=rule,**r,AP=average_precision_score(y,v),AUC=roc_auc_score(y,v)))
     for i in np.flatnonzero(call!=ref):
      moves.append(dict(panel=panel,method=method,budget=b,rule=rule,oid=idx[i],parent=q.parent.iloc[i],truth=q.truth.iloc[i],branch=q.branch.iloc[i],action='added' if call[i] else 'lost'))
    if panel=='OOF':
     audit[method+str(b)]=pd.Series(sel,index=idx).loc[audit.index];audit[method+'_fixed'+str(b)]=pd.Series(fix,index=idx).loc[audit.index]
     if b==32:
      for rule,call in [('actual_burden',v>np.sort(v[~y])[::-1][sum(~y&native)]),('native_floor',np.maximum(np.where(native,1.,-1.),m['p_'+method].values-pars.at[method,'zero'])>0)]:
       rows.append(dict(panel=panel,method=method,budget=6,rule=rule,**counts(y,call,native)))
    if method not in names:continue
    s=matrix(method);votes=dd[method+str(b)].values.reshape(20,n)
    ranks=np.stack([rankcall(p,y,b) for p in s])
    for j,p in enumerate(s):
     for rule,call,ref in [('rank',ranks[j],rank),('fixed',votes[j],frozen)]:
      st.append(dict(panel=panel,method=method,seed=seeds[j],budget=b,rule=rule,**counts(y,call,ref)))
    for k in q.branch.unique():
     u=q.branch.eq(k).values
     subperf.append(dict(panel=panel,method=method,branch=k,budget=b,n=u.sum(),mean_rank_call=ranks[:,u].mean(),mean_frozen_call=votes[:,u].mean(),final_call=sel[u].sum(),frozen_call=fix[u].sum()))
    if panel=='OOF':
     audit[method+'_runs'+str(b)]=pd.Series(ranks.sum(0),index=idx).loc[audit.index]
     z=pd.DataFrame(dict(oid=idx,parent=q.parent,method=method,budget=b,rank_sd=rankdata(-s,axis=1).std(0),selection=ranks.mean(0),fixed_selection=votes.mean(0)))
     summ.append(z)
  if panel=='OOF':save(audit.reset_index(),'recovery34.csv')
  for k in ['H','CC_raw','env_raw','evidence','raw_logistic','raw_tail_pairs','raw_constrained','increment','nested','guard','half_tail_pairs','half_constrained']:
   s=matrix(k) if k!='increment' else matrix('nested')-matrix('H')
   rank=rankdata(-s,axis=1);sd=rank.std(1);valid=sd>0
   corr=np.corrcoef(rank[valid]) if valid.sum()>1 else None
   def top(u,size):
    c=np.sort(u)[-size];return (u>c)*1.+(u==c)*(size-sum(u>c))/sum(u==c)
   topk={pct:np.array([top(v,max(1,int(n*pct/100))) for v in s]) for pct in [1,2,4]}
   ids=np.flatnonzero(valid)
   for j,l in combinations(range(len(ids)),2):
    i,v=ids[j],ids[l]
    stab.append(dict(panel=panel,method=k,seed1=seeds[i],seed2=seeds[v],spearman=corr[j,l],constant_runs=20-len(ids),**{'top'+str(pct):np.minimum(t[i],t[v]).sum()/t[i].sum() for pct,t in topk.items()}))
  for method in ['H','CC','envelope','nested','guard','half_constrained','half_tail_pairs','half_balanced']:
   p=m['p_'+method].values
   for lo,hi in zip([0,.02,.05,.10,.20,.40,.7],[.02,.05,.10,.20,.40,.7,1.001]):
    a=(p>=lo)&(p<hi)
    if not a.any():continue
    ci=binomtest(sum(y[a]),sum(a)).proportion_ci(method='exact')
    cal.append(dict(method=method,panel=panel,lo=lo,hi=hi,n=a.sum(),obs=y[a].mean(),pred=p[a].mean(),lower=ci.low,upper=ci.high))
   masks={'all':np.ones(n,bool),'ordinary_Ib_Ic':q.branch.isin(['Ib','Ic']).values,'Ic_BL':q.branch.eq('Ic_BL').values,'Ia':q.truth.eq('Ia').values,'II':q.truth.eq('II').values,'Ibc':y}
   if panel=='OOF':
    x=table(O/'fusion_transition_audit.csv').loc[idx]
    masks.update(long=x.span.ge(40).values,faint=x.peak_mag.ge(18.5).values,host_portable=x.portable.eq(True).values,host_unavailable=x.portable.ne(True).values,low_z=x.z_diagnostic.le(.05).values,higher_z=x.z_diagnostic.gt(.05).values,early=table(V/'roles.csv').loc[idx].trigger.lt(59580).values)
   for k,a in masks.items():
    if a.sum():shifts.append(dict(panel=panel,method=method,shift=k,n=a.sum(),obs=y[a].mean(),pred=p[a].mean(),brier=np.mean((p[a]-y[a])**2),alerts32=m[method+'32'].values[a].sum(),alerts56=m[method+'56'].values[a].sum()))
   wt=np.where(y,.02/y.mean(),.98/(1-y.mean()))
   shifts.append(dict(panel=panel,method=method,shift='prior_2pct',n=n,obs=.02,pred=np.average(p,weights=wt),brier=np.average((p-y)**2,weights=wt)))
 r=pd.DataFrame(rows)
 save(r,'comparison.csv');save(moves,'changes.csv.gz');save(st,'repeats.csv');save(stab,'component_stability.csv');save(cal,'reliability.csv');save(shifts,'calibration_shift.csv');save(pd.concat(summ),'selection_frequency.csv.gz');save(subperf,'subtype_selection.csv')
 new.loc[new.truth.eq('unresolved')&new.source_type.ne('-'),'truth']='outside'
 a=new.join(mean[['H32','H56','nested32','nested56','guard32','guard56']])
 save(a.groupby(['truth','full90'])[['H32','H56','nested32','nested56','guard32','guard56']].sum().reset_index(),'later_alerts.csv')
 print(r.query("panel=='OOF' and rule=='rank' and budget==32")[['method','TP','FP','gain','lost','fp_added']].to_string(index=False))
if __name__=='__main__':prepare();evaluate()

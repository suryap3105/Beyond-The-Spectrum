from base5 import *
from recovery5 import BUD,METHOD
from scipy.stats import beta,rankdata,binomtest,ks_2samp
from itertools import combinations
from sklearn.metrics import roc_auc_score,average_precision_score
def compare(y,sel,ref):
 a=metrics(y,sel);g=sel&~ref;l=ref&~sel;w=sum(y&g);v=sum(y&l)
 a.update(lost=v,new=w,net=w-v,FP_new=sum(g&~y),FP_lost=sum(l&~y),net_FP=sum(g&~y)-sum(l&~y),discordance_p=binomtest(w,w+v).pvalue if w+v else 1)
 a['FPR_upper95']=beta.ppf(.95,a['FP']+1,a['negative']-a['FP']) if a['FP']<a['negative'] else 1
 return a
def cohorts(h,short):
 panels={'OOF':h[(~h.quality)&(h.role=='crossfit')]}
 if short:return panels
 panels.update(transfer=table(Q/'panel.csv'),enriched=table(Q/'sensitivity/panel.csv'))
 r=table(T/'outcomes.csv')
 panels['later_known']=r[r.truth.isin(['Ia','II','Ibc'])]
 panels['post2025']=panels['later_known'][panels['later_known'].trigger>=61041]
 return panels
def evaluate(prefix):
 h=table(O/'roles.csv');pp=cohorts(h,bool(prefix))
 a=table(O/(prefix+'residual_predictions.csv'))
 v=pd.read_csv(O/(prefix+'bootstrap_scores.csv.gz'))
 rows=[];per=[];agree=[];cal=[];seeds=[];pair=[];changes=[]
 assert v.seed.nunique()==20
 for name,q in pp.items():
  if not q.truth.eq('Ibc').any():continue
  y=q.truth.eq('Ibc').values;u=a.loc[q.index];n=len(q)
  # Every member evaluated on identical parents. Consensus uses member-specific frozen selections.
  b=v[v.oid.isin(q.index)].set_index(['seed','oid']).loc[pd.MultiIndex.from_product([range(20),q.index])]
  def arr(k):return b[k].values.reshape(20,n)
  for method in METHOD:
   s=u[method].values
   for neg in ['II','Ia','91bg','Iax','IIb','normal']:
    ix=y|q.truth.eq(neg).values|q.branch.eq(neg).values
    if ix.sum()>sum(y):
     pair.append(dict(panel=name,method=method,neg=neg,negative=sum(ix&~y),Ibc=sum(y),AUC=roc_auc_score(y[ix],s[ix]),AP=average_precision_score(y[ix],s[ix])))
   scores=arr(method)
   ranks=rankdata(-scores,axis=1)
   p=u['p_'+method].values
   bins=np.array([0.,.02,.05,.10,.20,.40,.70,1.00001])
   for left,right in zip(bins,bins[1:]):
    f=(p>=left)&(p<right)
    if f.any():cal.append(dict(panel=name,method=method,left=left,right=right,n=sum(f),Ibc=sum(y[f]),mean=p[f].mean(),observed=y[f].mean(),Brier=np.mean((p-y)**2),ratio=p.mean()/y.mean()))
   sel={}
   for budget in BUD:
    col=method+str(budget);ref=u['H'+str(budget)].values
    native=arr(col)
    same=np.array([rankcall(x,y,budget) for x in scores])
    sel['S'+str(budget)]=native.mean(0)
    sel['retrospective_S'+str(budget)]=same.mean(0)
    for rule,call,baseline in [('frozen',u[col].values,ref),('equal_FPR',rankcall(s,y,budget),rankcall(u.H.values,y,budget)),('majority',native.mean(0)>.5,ref),('frequency_rank',rankcall(native.mean(0),y,budget),rankcall(u.H.values,y,budget))]:
     rows.append(dict(panel=name,method=method,rule=rule,budget=budget,**compare(y,call,baseline)))
     if method=='conditional' and rule in ('equal_FPR','frozen'):
      for i in np.where(call!=baseline)[0]:changes.append(dict(panel=name,rule=rule,budget=budget,oid=q.index[i],parent=q.parent.iloc[i],branch=q.branch.iloc[i],truth=q.truth.iloc[i],before=baseline[i],after=call[i]))
    for j in range(20):
     for rule,sc,bl in [('equal_FPR',same[j],rankcall(u.H.values,y,budget)),('frozen',native[j],ref)]:
      seeds.append(dict(panel=name,method=method,rule=rule,budget=budget,seed=j,**compare(y,sc,bl)))
   per.append(pd.DataFrame(dict(panel=name,method=method,oid=q.index,rank_sd=ranks.std(0),rank=ranks.mean(0),**sel)))
   # Mark ties via a shared fractional inclusion weight at the top-n boundary.
   def top(x,k):
    z=np.sort(x)[-k];return (x>z)*1.+(x==z)*(k-sum(x>z))/sum(x==z)
   if name in ['OOF','transfer','later_known']:
    topk={pct:np.stack([top(x,max(1,int(n*pct/100))) for x in scores]) for pct in [1,2,4]}
    corr=np.corrcoef(ranks)
    for i,j in combinations(range(20),2):
     agree.append(dict(panel=name,method=method,i=i,j=j,spearman=corr[i,j],**{'top'+str(k):np.minimum(t[i],t[j]).sum()/t[i].sum() for k,t in topk.items()}))
 results=pd.DataFrame(rows)
 print(prefix,results.query("panel in ['OOF','transfer','later_known'] and method in ['H','conditional'] and rule in ['equal_FPR','frozen']")[['panel','rule','method','budget','TP','FP','new','lost','FP_new']].to_string(index=False),flush=True)
 for file,d in [('recovery_comparison',results),('event_stability',pd.concat(per)),('ranking_stability',agree),('calibration_diagnostics',cal),('repeated_recovery',seeds),('discrimination',pair),('changes',pd.DataFrame(changes,columns='panel rule budget oid parent branch truth before after'.split()))]:
  write(d,prefix+file+'.csv')
 if not prefix:
  x=table(T/'outcomes.csv')
  unknown=a.loc[x.index].join(x[['truth','parent','full90']])
  write(unknown.reset_index().groupby(['truth','full90'])[['H32','H56','conditional32','conditional56']].sum().reset_index(),'censoring.csv')
  q=pp['OOF'];p=a.loc[q.index];y=q.truth.eq('Ibc').values;native=p.H_native.astype(str).eq('True').values
  native_rows=[]
  for b in BUD:
   for k in METHOD:
    call=p[k].values>np.sort(p.loc[~y,k].values)[::-1][sum(native&~y)]
    native_rows.append(dict(method=k,budget=b,policy='rank_to_actual_H_FP',**compare(y,call,native)))
    native_rows.append(dict(method=k,budget=b,policy='fixed_cut_vs_original_H',**compare(y,p[k+str(b)].values,native)))
  write(native_rows,'original_H.csv')
  # OOF H score for unsupported records is a sentinel, never an extra training rotation.
  diag=a[a.role=='diagnostic'].join(h[['parent','truth','branch']]);write(diag.reset_index(),'diagnostics.csv')
def drift():
 h=table(O/'roles.csv');pp=cohorts(h,False)
 x=pd.concat([pd.read_csv(T/'trajectories.csv.gz').query("arm=='full'").set_index('oid'),table(T/'historical_features.csv.gz')])
 z=table(P/'ledger.csv')
 rows=[]
 def build(name,q):
  y=x.loc[q.index,['span','snr','n','nights','peak','ebv','pairs']].copy()
  y['date']=q.trigger;y['z']=pd.to_numeric(q.redshift if 'redshift' in q else q.z if 'z' in q else z.z.reindex(q.index),errors='coerce')
  y['host_known']=q.host_known.astype(float) if name=='OOF' else np.nan
  return y
 p=pp['OOF'];a=build('OOF',p)
 for name,q in pp.items():
  if name=='OOF':continue
  b=build(name,q)
  for family in ['Ia','II','Ibc']:
   r=p[p.truth==family];s=q[q.truth==family]
   rows.append(dict(panel=name,truth=family,variable='prevalence',source=len(r)/len(p),target=len(s)/len(q)))
   for k in sorted(set(r.branch)|set(s.branch)):
    rows.append(dict(panel=name,truth=family,variable='type '+k,source=(r.branch==k).mean(),target=(s.branch==k).mean()))
   for k in a:
    u=a.loc[r.index,k].dropna();v=b.loc[s.index,k].dropna()
    rows.append(dict(panel=name,truth=family,variable=k,n0=len(u),n1=len(v),source=u.median(),target=v.median(),KS=ks_2samp(u,v).statistic if len(u)*len(v) else np.nan))
 write(rows,'distribution_shift.csv')
def evaluate_all():
 for p in ['','short_']:evaluate(p)
 drift()
if __name__=='__main__':evaluate_all()

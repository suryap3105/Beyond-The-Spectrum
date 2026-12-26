from lib4 import *
from scipy.stats import norm,ks_2samp
from sklearn.metrics import roc_auc_score
def auc_components(a,b):
 # Mann-Whitney estimator with half credit for ties.
 diff=a[:,None]-b[None,:]
 u=(diff>0).astype(float)+.5*(diff==0)
 return u.mean(),u.mean(1),u.mean(0)
def paired(y,p0,p1):
 a,b,c=auc_components(p0[y],p0[~y])
 x,d,e=auc_components(p1[y],p1[~y])
 se=np.sqrt((b-d).var(ddof=1)/len(b)+(c-e).var(ddof=1)/len(c))
 return dict(old_auc=a,new_auc=x,delta=x-a,lo=x-a-1.96*se,hi=x-a+1.96*se,p=2*norm.sf(abs(x-a)/se) if se>0 else np.nan)
def main():
 q=pd.read_csv(T/'axis_scores.csv.gz');h=table(T/'roles.csv');out=table(T/'outcomes.csv')
 z=q.query("calibration=='logistic' and history=='full' and role=='crossfit'")
 a={k:v.set_index('oid') for k,v in z.groupby('model')}
 summaries=[]
 for tag,subset in [('OOF',h.role.eq('crossfit')),('sparse',h.role.eq('crossfit')&~h.quality)]:
  for axis in ['CC','envelope','Ibc_Ia']:
   use=subset.copy()
   if axis=='envelope':use&=h.y.gt(0)
   elif axis=='Ibc_Ia':use&=h.y.ne(1)
   ids=h.index[use];ids=ids[a['rest'].loc[ids].usable]
   truth=h.y.loc[ids].values>(0 if axis=='CC' else 1)
   def val(m):
    v=a[m].loc[ids]
    return (v.Ibc/(v.Ia+v.Ibc) if axis=='Ibc_Ia' else v[axis]).values
   for other in ['plain','obs']:
    summaries.append(dict(panel=tag,axis=axis,baseline=other,n=len(ids),**paired(truth,val(other),val('rest'))))
 save(pd.DataFrame(summaries),'paired_auc.csv')
 print(pd.DataFrame(summaries).query("panel=='sparse'").round(4).to_string(index=False))
 cases0=table(T/'priority8.csv')
 g=q.query("role=='case' and model=='rest' and calibration=='logistic'")
 f=pd.read_csv(T/'trajectories.csv.gz').query("arm=='full'").set_index('oid')
 case=cases0[['parent','rival','H_p_Ibc','fusion_Ibc','n','spectra']].join(f[['inside','peak_sd','rest_mid','rest_post','rest_dv']])
 for k,v in g.groupby('history'):
  case=case.join(v.groupby('oid')[['CC','envelope','Ibc','usable','alert32','alert56']].mean().add_prefix(k+'_'))
 save(case.reset_index(),'case_axes.csv')
 print(case[['parent','rest_dv','full_CC','full_envelope','full_Ibc','full_alert32','full_alert56']].round(3).to_string(index=False))
 u=table(Q/'panel.csv')
 dev=pd.read_csv(PP/'results/scores.csv.gz').query("kind=='stream' and role=='evaluation' and day==90").set_index('oid')
 dx=tax().loc[dev.index]
 v=pd.read_csv(T/'rotation_looks.csv.gz')
 shift=[];drift=[];flips=[]
 for tag,path in [('historical',Q),('enriched',Q/'sensitivity')]:
  t=table(path/'panel.csv')
  if tag=='historical':panel=v
  else:
   panel=pd.read_csv(path/'measurements.csv.gz').query("kind=='chron'")
  avg=panel.groupby(['oid','day'],as_index=False)[['sub_Ibc','static32','static56','n','span']].mean()
  final=avg[avg.day==90].set_index('oid').loc[t.index]
  if tag=='historical':
   for cl in ['Ia','II','Ibc']:
    ix=dx.index[dx.truth.eq(cl)];jx=t.index[t.truth.eq(cl)]
    for col in ['sub_Ibc','n','span']:
     test=ks_2samp(dev.loc[ix,col],final.loc[jx,col])
     drift.append(dict(truth=cl,key=col,dev_median=dev.loc[ix,col].median(),test_median=final.loc[jx,col].median(),ks=test.statistic,p=test.pvalue))
  target=t.truth.eq('Ibc')
  for b in [32,56]:
   for scope,w in [('day90',final),('ever',avg.sort_values('sub_Ibc').drop_duplicates('oid',keep='last').set_index('oid').loc[t.index])]:
    s=w.sub_Ibc.values;cut=w['static'+str(b)].values
    for correction in ['fixed','prior_sensitivity','rank']:
     # Historical prevalence is diagnostic only, never refit or use to allocate alerts.
     prior_adj=logit(target.mean())-logit(83/1493)
     p=expit(logit(s)+prior_adj) if correction=='prior_sensitivity' else s
     call=rankcall(p,target.values,b) if correction=='rank' else p>=cut
     shift.append(dict(cohort=tag,scope=scope,mode=correction,budget=b,allowed=sum(~target)*b//1410,prevalence=target.mean(),multiplier=np.exp(prior_adj),**metrics(target.values,call)))
   if tag=='historical':
    w=v.groupby(['oid','rotation'])['selected'+str(b)].max().unstack()
    for cl,s in t.groupby('truth'):
     k=w.loc[s.index].sum(1)
     flips.append(dict(budget=b,truth=cl,total=len(s),none=sum(k==0),any=sum(k>0),all=sum(k==5),disagree=sum((k>0)&(k<5))))
 save(pd.DataFrame(shift),'prior_sensitivity.csv');save(pd.DataFrame(drift),'class_shift.csv');save(pd.DataFrame(flips),'disagreement.csv')
 print(pd.DataFrame(shift).query("cohort=='historical' and scope=='ever'").round(4).to_string(index=False))
 # Freeze status preserved even for events with unknown truth. Show best and worst FP bounds.
 rows=[]
 g=q.query("role=='external' and calibration=='logistic' and model=='rest' and history=='full'")
 for k,v0 in [(str(k),v0.set_index('oid')) for k,v0 in g.groupby('rotation')]+[('mean',g.groupby('oid').mean(numeric_only=True))]:
  v0=v0.loc[out.index]
  for b in [32,56]:
   hit=(v0.Ibc>v0['cut'+str(b)])&v0.usable.eq(1)
   for status,sel in [('all',out.full90.notna()),('complete',out.full90),('short',~out.full90)]:
    a1=hit&sel;known=out.truth.ne('unresolved')
    row=dict(rotation=k,budget=b,subset=status,n=sum(sel),alerts=sum(a1),confirmed=sum(a1&known&out.truth.eq('Ibc')),known_false=sum(a1&known&out.truth.ne('Ibc')),outside=sum(a1&~known&out.source_type.ne('-')),unknown=sum(a1&out.source_type.eq('-')))
    rows.append(row)
 save(pd.DataFrame(rows),'unknown_alerts.csv')
if __name__=='__main__':main()

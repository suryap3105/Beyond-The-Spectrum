"""One state and at most one escalation per physical parent, independent of the number of looks."""
from build import *
from collections import defaultdict
from scipy.special import expit,logit
def threshold(s,b):
 return np.nextafter(np.sort(np.asarray(s))[::-1][int(len(s)*b/1410)],np.inf)
def cuts(q,tax):
 r=[]
 for k,g in q[(q.role=='threshold')&q.kind.eq('stream')].groupby('rotation'):
  g=g[g.oid.map(tax.truth)!='Ibc']
  assert g.groupby('oid').size().eq(len(days)).all()
  for key in ['broad','sub']:
   s=g.pivot(index='oid',columns='day',values=key+'_Ibc')[days]
   z=logit(s.clip(1.e-9,1-1.e-9))
   med=z.median();sd=z.std().clip(.15)
   top=((z-med)/sd).max(axis=1)
   lr=g.groupby('oid').lr.max()
   for b in cfg['budget']:
    lim=threshold(top,b)
    row=dict(rotation=k,budget=b,model=key,negative_parents=len(s),lr=threshold(lr,b))
    for day in days:row['t'+str(day)]=expit(med[day]+lim*sd[day])
    r.append(row)
 return pd.DataFrame(r)
def scored(q,r,key,b):
 a=q.copy()
 c=r[(r.model==key)&(r.budget==b)].set_index('rotation')
 a['timecut']=np.nan
 for t in days:
  m=a.day.eq(t);a.loc[m,'timecut']=a.loc[m,'rotation'].map(c['t'+str(t)])
 a['lrcut']=a.rotation.map(c.lr)
 a['staticcut']=a['static'+str(b)]
 a['score']=a[key+'_Ibc']
 return a
def persistent(q,trigger,receipt,method,cap):
 # Only market-time data in this function. Timestamps are observed MJD plus the scheduled checkpoint.
 z=q[['oid','day','score','staticcut','timecut','lr','lrcut','n']].copy()
 z['when']=z.oid.map(trigger)+z.day
 z['receipt']=z.oid.map(receipt)
 assert z.when.notna().all()
 if method=='fixed':z['margin']=logit(z.score)-logit(z.staticcut)
 elif method=='time':z['margin']=logit(z.score)-logit(z.timecut)
 elif method=='ratio':z['margin']=z.lr-z.lrcut
 elif method=='queue':z['margin']=logit(z.score)-logit(z.staticcut)
 else:raise ValueError(method)
 if method=='queue':
  # Batch only measurements available by the close of the observing day.
  z['when']=np.ceil(z.when)
 z=z.sort_values(['when','margin','oid'],ascending=[True,False,True])
 issued={};state={};seen=set();rows=[];budget=cap
 for o,day,when,p,m,n,rec in z[['oid','day','when','score','margin','n','receipt']].itertuples(index=False,name=None):
  seen.add(o);old=state.get(o,'monitoring');fire=False
  if pd.notna(rec) and rec<=when:now='resolved'
  elif o in issued:now='escalated'
  elif m>=0 and (method!='queue' or (n>=3 and len(issued)<budget)):
   now='escalated';issued[o]=day;fire=True
  elif m>=-np.log(2):now='candidate'
  else:now='monitoring'
  state[o]=now
  rows.append((o,day,when,old,now,fire,m))
 # No replenishment from retrospective truth. A funded review slot is spent permanently.
 assert sum(t[5] for t in rows)==len(issued)
 if method=='queue':assert len(issued)<=cap
 return pd.DataFrame(rows,columns=['oid','day','mjd','previous','state','first_alert','margin'])
def summary(q,tax,r,domain='development'):
 metrics=[];states=[]
 truth=tax.truth.eq('Ibc')
 for key in ['broad','sub']:
  for b in cfg['budget']:
   s=scored(q,r,key,b)
   if domain!='development':
    s=s.groupby(['oid','day'],as_index=False)[['score','staticcut','timecut','lr','lrcut','n']].mean()
   assert not s.duplicated(['oid','day']).any()
   # Fixed reservation size. External slots scaled by cohort size, never by test labels.
   cap=b if domain=='development' else int(np.floor(b*len(tax)/1493))
   for method in ['fixed','time','ratio','queue']:
    if method=='ratio' and key!='sub':continue
    w=persistent(s,tax.trigger,tax.classification_receipt_mjd,method,cap)
    w['policy']=method;w['budget']=b;w['model']=key
    states.append(w)
    first=w[w.first_alert].set_index('oid').day
    for t in days:
     call=first.reindex(tax.index).le(t);tp=call&truth;fp=call&~truth
     pec=tax.branch.isin(['91bg','Iax','00cx'])
     metrics.append(dict(domain=domain,model=key,policy=method,budget=b,day=t,TP=tp.sum(),FP=fp.sum(),
         pecFP=sum(call&pec),II_FP=sum(call&tax.truth.eq('II')),alerts=call.sum(),
         median_first_TP=first.reindex(tax.index[tp]).median() if tp.any() else np.nan,
         real_receipts=tax.classification_receipt_mjd.notna().sum(),queue_cap=cap))
 write(pd.concat(states),domain+'_states.csv.gz')
 out=pd.DataFrame(metrics)
 write(out,domain+'_sequential.csv')
 print(out[out.day.eq(90)][['model','policy','budget','TP','FP','pecFP','median_first_TP']].to_string(index=False))
 return out
if __name__=='__main__':
 q=pd.read_csv(O/'scores.csv.gz');t=table(O/'taxonomy.csv').query('not quality')
 r=cuts(q,t);write(r,'sequential_cuts.csv')
 summary(q.query("role=='evaluation' and kind=='stream'"),t,r)

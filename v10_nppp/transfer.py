from common import *
from sklearn.metrics import roc_auc_score
def devdata():
 s=old('scores.csv.gz').query("kind=='stream'")
 m=table(O/'taxonomy.csv').query('not quality')
 return s,m
def historical(s,m):
 # Fit a single static logit offset to a complete historical horizon. Threshold parents only.
 tr=m[m.trigger+90<60310]
 a=s[(s.role=='threshold')&s.oid.isin(tr.index)&~s.oid.map(tr.truth).eq('Ibc')]
 a=a[a.rotation.eq(a.groupby('oid').rotation.transform('min'))]
 rows=[]
 for b in BUD:
  top=(logit(a.sub_Ibc)-logit(a['static'+str(b)])).groupby(a.oid).max()
  rows.append(dict(budget=b,margin=policy.threshold(top,b),n=len(top)))
 save(pd.DataFrame(rows),'historical_margin.csv')
 # Relative calendar release dates from complete 2019-22 trigger years only.
 date=pd.to_datetime(tr.trigger-40587,unit='D')
 a=date[date.dt.year.between(2019,2022)]
 schedule=np.sort(a.dt.dayofyear.to_numpy()-1)
 save(pd.DataFrame(dict(offset=schedule)),'pace.csv')
 return {r['budget']:r['margin'] for r in rows},schedule
def pace(q,trigger,cap,schedule):
 a=q.copy();a['when']=np.ceil(a.oid.map(trigger)+a.day)
 a['margin']=logit(a.score)-logit(a.staticcut)
 a=a.sort_values(['when','margin','oid'],ascending=[True,False,True])
 issued=set();rows=[]
 for r in a.itertuples():
  slots=int(cap*np.searchsorted(schedule,r.when-60676,side='right')/len(schedule))
  ok=r.margin>=0 and r.n>=3 and r.oid not in issued and len(issued)<slots
  if ok:issued.add(r.oid)
  rows.append((r.oid,r.day,r.when,ok,slots))
 return pd.DataFrame(rows,columns=['oid','day','mjd','first_alert','released'])
def averaged(a):
 return a.groupby(['oid','day'],as_index=False)[['score','staticcut','timecut','lr','lrcut','n']].mean()
def main():
 freeze()
 dev,mt=devdata();offset,schedule=historical(dev,mt)
 cuts=old('sequential_cuts.csv')
 a=read('measurements.csv.gz').query("kind=='chron'")
 z=old('external_rotations.csv.gz')
 mz=table(O/'validation_parents.csv')
 m=table(out/'panel.csv')
 results=[];drift=[];ledger=[];by_rotation=[]
 for tag,x,w in [('development',dev.query("role=='evaluation'"),mt),('ZTF_previous',z,mz[mz.domain.eq('ZTF')]),('2025',a,m),('later',a,m[m.panel.eq('later')]),('undrawn',a,m[m.panel.eq('undrawn')]),('two_visits',a,m[m.n>=2])]:
  truth=w.truth.eq('Ibc');q=x[x.oid.isin(w.index)]
  assert not w.classification_receipt_mjd.notna().any()
  for b in BUD:
   cap=int(b*len(w)//1493)
   g=policy.scored(q,cuts,'sub',b)
   u=averaged(g);assert len(u)==len(w)*6
   for day,df in u.groupby('day'):
    p=df.score;t=df.oid.map(truth)
    gap=logit(p)-logit(df.staticcut)
    drift.append(dict(panel=tag,budget=b,day=day,n=len(df),Ibc=t.sum(),prevalence=t.mean(),mean_p=p.mean(),brier=((p-t.astype(float))**2).mean(),
      auc=roc_auc_score(t,p),median_n=df.n.median(),lt3=(df.n<3).mean(),p90_Ibc=p[t].quantile(.90),neg98=p[~t].quantile(.98),
      static_gap_pos=gap[t].median(),time_gap_pos=(logit(p)-logit(df.timecut))[t].median(),lr_gap_pos=(df.lr-df.lrcut)[t].median(),
      static=df.staticcut.median(),time=df.timecut.median(),lr=df.lrcut.median()))
   for r,v in g.groupby('rotation'):
    for method in ['fixed','time','ratio']:
     calls=policy.persistent(v,w.trigger,w.classification_receipt_mjd,method,cap)
     pos=calls[calls.first_alert].oid.map(truth)
     by_rotation.append(dict(panel=tag,rotation=r,policy=method,budget=b,TP=pos.sum(),FP=(~pos).sum()))
   for method in ['fixed','time','ratio','queue']+(['historical','historical_queue','paced','historical_paced'] if tag=='2025' else []):
    y=u.copy()
    if method.startswith('historical'):y['staticcut']=expit(logit(y.staticcut)+offset[b])
    if 'paced' in method:d=pace(y,w.trigger,cap,schedule)
    else:d=policy.persistent(y,w.trigger,w.classification_receipt_mjd,{'historical':'fixed','historical_queue':'queue'}.get(method,method),cap)
    d['method']=method;d['budget']=b
    if tag=='2025':ledger.append(d)
    alerts=d[d.first_alert].set_index('oid');assert alerts.index.is_unique
    if 'queue' in method or 'paced' in method:assert len(alerts)<=cap
    for day in days:
     call=alerts.day.reindex(w.index).le(day)
     tp=sum(call&truth);fp=sum(call&~truth)
     results.append(dict(panel=tag,policy=method,budget=b,cap=cap,day=day,n=len(w),Ibc=sum(truth),TP=tp,FP=fp,II_FP=sum(call&w.truth.eq('II')),
        std_precision_083=(tp/sum(truth)*.083)/max(1e-15,tp/sum(truth)*.083+fp/sum(~truth)*.917) if tp+fp else np.nan))
 r=pd.DataFrame(results)
 save(r,'transfer.csv');save(pd.DataFrame(drift),'drift.csv');save(pd.DataFrame(by_rotation),'rotations.csv')
 save(pd.concat(ledger),'states.csv.gz')
 print(r.query("day==90 and budget==56 and panel in ['2025','later','ZTF_previous','development']").to_string(index=False))
if __name__=='__main__':main()

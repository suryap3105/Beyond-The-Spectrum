"""Frozen-decision crossing forecasts. No identity, outcome, redshift or downstream measurement in matching."""
from paired import *
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
def vectors(a,key):
 return np.c_[score(a,key),np.log1p(a.n),np.log1p(a.span.fillna(0))]
def neighbours(dev,test,count=40):
 # Fixed scales, so no population fit or normalization on the test distribution.
 d=cdist(test/[2,2,1,2],dev/[2,2,1,2])
 ix=np.argsort(d,axis=1,kind='stable')[:,:count]
 return ix,np.take_along_axis(d,ix,axis=1)
def pair_days(q,i,j):
 z=q[q.day.eq(i)].set_index('oid')
 return z,q[q.day.eq(j)].set_index('oid').loc[z.index]
def forecast():
 freeze()
 a=read('measurements.csv.gz');md=table(O/'taxonomy.csv')
 dev=old('scores.csv.gz').query("kind=='stream' and role=='evaluation'")
 dev=dev[dev.oid.map(md.trigger)+90<60310]
 d=a[a.role.eq('evaluation')&a.oid.isin(dev.oid)]
 test=average(a.query("role=='external'"))
 t=test[test.kind.eq('chron')]
 m=table(out/'panel.csv')
 flags=read('contrasts.csv.gz').query("kind=='offer'").set_index('oid')
 pred=[];summary=[]
 for action in ('early','late','colour','prefix'):
  if action in ('early','late'):
   i,j=(0,7) if action=='early' else (30,90)
   da,db=pair_days(dev,i,j);ta,tb=pair_days(t,i,j)
  else:
   k='offer' if action=='colour' else 'prefix'
   da,db=two(d,k);ta,tb=two(test,k)
  if not len(da) or not len(ta):
   print(action,'support',len(da),len(ta));continue
  hist,cur=vectors(da,'sub'),vectors(ta,'sub')
  delta=score(db)-hist[:,:2];actual=score(tb)
  ix,dist=neighbours(hist,cur)
  for b in BUD:
   col='static'+str(b)
   cut=logit(ta[col].values);dc=logit(da[col].values)
   gap=cut-decision(cur[:,:2]);dm=dc-decision(hist[:,:2])
   di=np.flatnonzero(dm>0)
   if not len(di):continue
   # Model only upwards transitions of currently sub-threshold parents.
   gap_ix=di[np.argsort(abs(gap[:,None]-dm[di]),axis=1,kind='stable')[:,:40]]
   dev_cross=decision(score(db))>=dc
   estimate=(decision(cur[:,None,:2]+delta[ix])>=cut[:,None]).mean(1)
   q=pd.DataFrame(dict(action=action,budget=b,historical_n=len(da),donors=ix.shape[1],gap=gap,
     predicted=estimate,gap_only=dev_cross[gap_ix].mean(1),constant=dev_cross[di].mean(),observed=decision(actual)>=cut,
     mean_distance=dist.mean(1),returned=tb.n.values>ta.n.values),index=ta.index)
   if action=='colour':q['returned']=flags.returned.reindex(q.index)
   q=q[q.gap>0].join(m[['truth','panel']]);pred.append(q.reset_index())
   for tag,group in [('all',q),('later',q[q.panel.eq('later')]),('completed',q[tb.n.reindex(q.index).gt(ta.n.reindex(q.index))]),('true_Ibc',q[q.truth.eq('Ibc')])]:
    if not len(group):continue
    obs=group.observed.astype(int);row=dict(action=action,budget=b,scope=tag,n=len(group),available=sum(group.returned),crossed=obs.sum(),Ibc=sum(group.truth.eq('Ibc')),tp=sum(group.truth.eq('Ibc')&group.observed),rate=obs.mean())
    for key in ['predicted','constant','gap_only']:
     row[key]=group[key].mean()
     row[key+'_brier']=np.mean((group[key]-obs)**2)
     if obs.nunique()>1:row[key+'_auc']=roc_auc_score(obs,group[key])
    summary.append(row)
 s=pd.DataFrame(summary);save(s,'forecast_test.csv');save(pd.concat(pred),'forecasts.csv.gz')
 print(s[s.scope.eq('all')].round(5).to_string(index=False))
if __name__=='__main__':forecast()

from base5 import *
from scipy.spatial.distance import cdist
from history5 import raw
sys.path.insert(0,str(R/'v10_n'))
from physical import evidence
def run():
 h=table(O/'roles.csv');h=h[(~h.quality)&h.role.isin(['cut','crossfit'])]
 _,dev,*_=joblib.load(N/'observed.joblib');old,_=raw()
 val=table(Q/'panel.csv');training=h[h.role=='crossfit'];cut=h[h.role=='cut']
 ids=training.index.append(cut.index).append(val.index);n=len(training);start=len(h)
 d0=pd.concat([table(R/'v101s/results/joint_parents.csv').MWEBV.reindex(h.index),val.ebv])
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 features=[];moves=[]
 for o in ids:
  d=dev[o] if o in h.index else old[o]
  dt=d[:,0]-d[0,0];past=d[dt<=14]
  def score(a):
   s=evidence(bank,a,[],d0[o],d[0,0])
   return s[2]-np.logaddexp(s[0]+np.log(.78),s[1]+np.log(.22))
  before=score(past)
  features.append([before,np.log1p(len(past)),dt[len(past)-1],np.log1p(past[-1,2]/past[-1,3]),past[-1,1]])
  row=[]
  for b in (0,1):
   nextpt=d[(dt>14)&(dt<=21)&(d[:,1]==b)&(d[:,2]>=3*d[:,3])]
   row.append([score(np.vstack([past,nextpt[:1]])),nextpt[0,0]] if len(nextpt) else [np.nan,np.nan])
  moves.append(row)
 x=np.array(features);a=np.array(moves);rows=[]
 ix=cdist(x[start:]/[4,1,6,1,1],x[:n]/[4,1,6,1,1]).argsort()[:,:60]
 for budget in [32,56]:
  neg=x[n:start,0][cut.truth.ne('Ibc')]
  threshold=np.sort(neg)[::-1][len(neg)*budget//1410]
  pre=x[:,0]>threshold
  for b,k in enumerate(['g','r','i','NIR','spectrum']):
   f=pd.DataFrame(dict(oid=val.index,budget=budget,action=k,threshold=threshold,trigger=val.trigger.values,decision_mjd=val.trigger.values+14,classification_available=val.classification_receipt_mjd.values,before=pre[start:]))
   for col in ['attempt','failed','exposure_seconds','receipt_mjd','actual_cost','net_utility']:f[col]=np.nan
   if b<2:
    ret=np.isfinite(a[:,b,0])
    delta=np.where(ret,(a[:,b,0]>threshold).astype(int)-pre.astype(int),0)
    use=delta[:n]*np.where(training.truth=='Ibc',1.,-7/3)
    good=ret[ix];count=good.sum(1);p=good.mean(1)
    f['available_p']=p;f['donors_returned']=count
    f['gain_p_given_return']=np.divide((use[ix]>0).sum(1),count,out=np.full(len(ix),np.nan),where=count>0)
    f['delta_U_given_return']=np.divide(use[ix].sum(1),count,out=np.full(len(ix),np.nan),where=count>0)
    f['gross_U']=p*f.delta_U_given_return
    f['return_observed']=ret[start:].astype(float);f['observed_mjd']=a[start:,b,1]
    f['change']=delta[start:];f['realized_gross']=delta[start:]*np.where(val.truth=='Ibc',1.,-7/3)
    f['status']='survey opportunity proxy'
   else:f['status']='no comparable return history'
   rows.append(f)
 d=pd.concat(rows,ignore_index=True);d['preferred_if_free']=False
 usable=d[d.gross_U>0]
 d.loc[usable.groupby(['budget','oid']).gross_U.idxmax(),'preferred_if_free']=True
 result=[]
 for (b,k),q in d[d.action.isin(['g','r'])].groupby(['budget','action']):
  u=q[q.return_observed==1];res=u.realized_gross.gt(0)
  result.append(dict(budget=b,action=k,n=len(q),returns=len(u),predicted_return=q.available_p.mean(),observed_return=q.return_observed.mean(),brier_return=((q.return_observed-q.available_p)**2).mean(),forecast_improvement=u.gain_p_given_return.mean(),improved=res.mean(),brier_improve=((u.gain_p_given_return-res)**2).mean(),forecast_gross=q.gross_U.sum(),actual_gross=q.realized_gross.sum(),choices=q.preferred_if_free.sum(),choice_utility=q[q.preferred_if_free].realized_gross.sum()))
 write(d,'shadow_observations.csv');write(result,'shadow_summary.csv');print(pd.DataFrame(result).round(4).to_string(index=False))
if __name__=='__main__':run()

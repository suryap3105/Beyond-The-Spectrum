"""Conditional empirical joint samples, for retrospective opportunity forecasts only."""
from core6 import *
from scipy.spatial.distance import cdist
sys.path.insert(0,str(D))
from history5 import raw
sys.path.insert(0,str(R/'v10_n'))
from physical import evidence
def run():
 h=table(V/'roles.csv');h=h[(~h.quality)&h.role.isin(['cut','crossfit'])]
 _,dev,*_=joblib.load(N/'observed.joblib');old,_=raw()
 val=table(Q/'panel.csv');train=h[h.role=='crossfit'];cut=h[h.role=='cut']
 ids=train.index.append(cut.index).append(val.index);n=len(train);start=len(h)
 assert ids.is_unique
 dust=pd.concat([table(R/'v101s/results/joint_parents.csv').MWEBV.reindex(h.index),val.ebv])
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 features=[];moves=[];actions=['g','r','day19_proxy']
 for o in ids:
  d=dev[o] if o in h.index else old[o]
  dt=d[:,0]-d[0,0];past=d[dt<=14]
  def score(a):
   s=evidence(bank,a,[],dust[o],d[0,0])
   return np.array([s[2]-np.logaddexp(s[0]+np.log(.78),s[1]+np.log(.22)),s[2]-s[0],s[2]-s[1]])
  before=score(past)
  features.append([*before,np.log1p(len(past)),dt[len(past)-1],np.arcsinh(past[-1,2]/past[-1,3]),past[-1,1]])
  ok=(dt>14)&(dt<=21)&(d[:,2]>=3*d[:,3])
  for k in range(3):
   use=ok&((d[:,1]==k) if k<2 else (abs(dt-19)<=1))
   point=d[use][:1];got=len(point)>0
   after=score(np.vstack([past,point])) if got else before
   moves.append([got,point[0,0] if got else np.nan,point[0,2] if got else np.nan,*after])
 x=np.array(features);a=np.array(moves).reshape(len(x),3,6)
 assert np.isfinite(x).all()
 scale=np.array([4,6,6,1,6,1,1])
 ix=cdist(x[start:]/scale,x[:n]/scale).argsort()[:,:60]
 save(pd.DataFrame(dict(oid=np.repeat(val.index,60),sample=np.tile(np.arange(60),len(val)),donor=train.index[ix.ravel()])),'shadow_draws.csv.gz')
 save(pd.DataFrame(x,index=ids,columns='score vs_Ia vs_II log_n span asinh_snr last_band'.split()).rename_axis('oid').reset_index(),'shadow_inputs.csv')
 truth=pd.concat([train.truth,cut.truth,val.truth]).eq('Ibc').values
 neg=np.sort(x[n:start,0][cut.truth.ne('Ibc')]);percent=lambda z:neg.searchsorted(z)/len(neg)
 results=[];joint=[];summary=[]
 for budget in BUD:
  threshold=neg[::-1][len(neg)*budget//1410];pre=x[:,0]>threshold;by=[]
  for k,act in enumerate(actions+['i','NIR','spectroscopy']):
   row=pd.DataFrame(dict(oid=val.index,budget=budget,action=act,threshold=threshold,decision_mjd=val.trigger.values+14))
   if k>=3:
    row['status']='unestimable';results.append(row);continue
   row['status']='archived opportunity proxy'
   ret,t,flux,after,ia,ii=a[:,k].T
   delta=(after>threshold).astype(int)-pre.astype(int)
   z=pd.DataFrame(dict(returned=ret,mjd=t,flux=flux,dIa=ia-x[:,1],dII=ii-x[:,2],rank_move=percent(after)-percent(x[:,0]),dTP=delta*truth,dFP=delta*(~truth),change=delta))
   z['utility']=z.dTP-(7/3)*z.dFP;z['benefit']=z.utility.gt(0).astype(float)
   joint.append(z.iloc[:n].assign(oid=train.index,budget=budget,action=act))
   for key in z.drop(columns='mjd'):
    data=z[key].values;draw=data[ix];row['observed_'+key]=data[start:]
    if key=='flux':
     for p in [.1,.5,.9]:row['conditional_flux_'+str(p)]=np.nanquantile(draw,p,axis=1)
    else:
     row['expected_'+key]=draw.mean(axis=1)
     if key in ['rank_move','dIa','dII','utility']:
      for p in [.1,.9]:row[key+str(p)]=np.quantile(draw,p,axis=1)
   row['p_good_if_return']=row.expected_benefit/row.expected_returned.replace(0,np.nan)
   row['observed_mjd']=t[start:]
   by.append(row);results.append(row)
  # Freeze choice before consulting realized return or utility.
  pick=by[1].expected_utility.values>by[0].expected_utility.values
  chosen=pd.concat([by[0][~pick],by[1][pick]]).sort_index()
  choice=chosen.copy();choice['pick']=chosen.action;choice['action']='best_gr_if_free';results.append(choice)
  for q in by+[choice]:
   got=q.observed_returned.eq(1)
   summary.append(dict(budget=budget,action=q.action.iloc[0],n=len(q),forecast=q.expected_returned.mean(),observed=got.mean(),brier=((q.expected_returned-q.observed_returned)**2).mean(),pred_good=q.p_good_if_return[got].mean(),obs_good=q.observed_benefit[got].mean(),expected_FP=q.expected_dFP.sum(),deltaFP=q.observed_dFP.sum(),deltaTP=q.observed_dTP.sum(),expected_U=q.expected_utility.sum(),proxy_U=q.observed_utility.sum()))
 save(pd.concat(joint),'shadow_joint.csv.gz');save(pd.concat(results),'shadow_forecast.csv.gz');save(summary,'shadow_summary.csv')
 print(pd.DataFrame(summary).round(3).to_string(index=False))
if __name__=='__main__':run()

"""Shadow-only retrospective forecasts for each next-band offer at 0, 7, 14 and 30 days."""
from lib4 import *
from scipy.spatial.distance import cdist
sys.path.insert(0,str(R/'v10_n'))
from physical import evidence
def main():
 lock_data();m,ext=cohort();h=table(T/'roles.csv')
 h=h[h.role.eq('crossfit')&~h.quality]
 _,full,*_=joblib.load(N/'observed.joblib')
 dust=pd.concat([table(R/'v101s/results/joint_parents.csv').MWEBV.reindex(h.index),m.ebv])
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 def fit(d,e):
  u=evidence(bank,d,[],e,d[0,0])[:3]
  return u[2]-u[:2]
 prior=np.log((sum(h.y==2)+1)/(h.y.value_counts().sort_index().values[:2]+1))
 rows=[];totals=[]
 for day in (0,7,14,30):
  prefix=[];moves=[]
  eligible=m.index[m.horizon>=day+7]
  for o in h.index.append(eligible):
   d=ext[o] if o in ext else full[o];time=d[:,0]-d[0,0]
   d0=d[time<=day];s=fit(d0,dust[o])
   prefix.append([*s,np.log1p(len(d0)),time[len(d0)-1],np.log1p(d0[-1,2]/d0[-1,3]),d0[-1,1]])
   pair=[]
   for b in range(2):
    g=d[(time>day)&(time<=day+7)&(d[:,1]==b)&(d[:,2]>=3*d[:,3])]
    pair.append(fit(np.vstack([d0,g[:1]]),dust[o])-s if len(g) else [np.nan,np.nan])
   moves.append(pair)
  z=np.array(prefix);dev=z[:len(h)];test=z[len(h):]
  scale=np.array([4.,4.,1.,7.,1.,1.])
  distance=cdist(test/scale,dev/scale)
  ix=distance.argsort(1)[:,:60]
  def odds(x):return -np.logaddexp(-x[...,0]-prior[0],-x[...,1]-prior[1])
  for b in range(2):
   gain=np.array(moves)[:,b]
   sample=gain[ix];ok=np.isfinite(sample[:,:,0])
   J=np.nansum(sample[:,:,0]+sample[:,:,1],axis=1)/ok.sum(1).clip(1)
   cur=odds(test[:,:2])
   change=odds(test[:,None,:2]+sample)-cur[:,None]
   chance=ok.mean(1);improve=(change>0).sum(1)/ok.sum(1).clip(1)
   act=gain[len(h):];received=np.isfinite(act[:,0])
   real=odds(test[:,:2]+act)-cur
   a=pd.DataFrame(dict(oid=eligible,day=day,band='gr'[b],usable_p=chance,donor_returns=ok.sum(1),
    conditional_improve_p=np.where(chance>0,improve,np.nan),joint_p=chance*improve,J_given_return=np.where(chance>0,J,np.nan),
    expected_J=chance*J,received=received,dIa=act[:,0],dII=act[:,1],measured_logit_gain=real))
   rows.append(a)
   totals.append(dict(day=day,band='gr'[b],events=len(a),pred_available=chance.mean(),available=received.mean(),
    predicted_improve=improve[received].mean(),improved=(real[received]>0).mean(),
    availability_brier=((chance-received)**2).mean(),conditional_brier=((improve[received]-(real[received]>0))**2).mean()))
  print(day,flush=True)
 q=pd.concat(rows);save(q,'shadow.csv.gz');save(pd.DataFrame(totals),'shadow_summary.csv')
if __name__=='__main__':main()

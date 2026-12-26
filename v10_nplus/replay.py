from nplus_common import *
from observe import observe
from scipy.special import logsumexp,softmax
from physical import t4
import original_h as timing_h

def schedule(arm,a,cost,H):
 if arm=='A':
  # Re-evaluate the original adaptive policy after removing unavailable offers.
  # Filtering completed H schedules could condition later choices on excluded flux.
  eligible=np.r_[0,1+np.flatnonzero(cost[1:]==cfg['seconds'])]
  return eligible[timing_h.choose(a[eligible],cost[eligible],timing_h.MAIN)[0]]
 sel=[0];m=cfg['extended'];anchor=0
 for i in range(1,len(a)):
  day=a[i,0]-a[0,0]
  if day>90 or len(sel)>cfg['attempts']:break
  if cost[i]!=cfg['seconds']:continue
  if arm=='B':take=True
  if arm=='C':take=day>=m[len(sel)-1] and a[i,0]-a[sel[-1],0]>=1
  if arm=='D':
   dt=a[i,0]-a[anchor,0]
   if sel[-1]==anchor and dt<=cfg['pair_days']:
    take=a[i,1]!=a[anchor,1]
   else:
    take=dt>=(cfg['repeat_days'] if sel[-1]!=anchor else cfg['pair_days'])
    if take:anchor=i
  if take:sel.append(i)
 return np.array(sel)

def likelihood(bank,a,indices,lim,dust):
 # V10.N likelihood, amortizing the pretrigger limits over all causal views.
 v=a[indices,:4]
 t,b,f,e=v.T
 redden=10**(-.4*EXT*dust)
 def at(t,b):
  r=(t+60).clip(0,150);i=r.astype(int);b=b.astype(int)
  return (bank[i,b]+(r-i)[:,None]*(bank[(i+1).clip(max=150),b]-bank[i,b]))*redden[b,None]
 mu=at(t-t[0],b)
 sd=np.hypot(e[:,None],.20*mu)
 ll=-np.log(sd)-2.5*np.log1p(.25*((mu-f[:,None])/sd)**2)
 select=np.log(t4((mu[0]-3*e[0])/sd[0]).reshape(3,-1).mean(1).clip(1.e-20))
 chosen={}
 for dt,band,u in lim:
  if -60<=dt<0 and u>0:
   key=(np.floor(dt),band)
   if key not in chosen or u<chosen[key][2]:chosen[key]=(dt,band,u)
 if chosen:
  tt,bb,x=np.array(list(chosen.values())).T
  pred=at(tt,bb)
  ll[0]+=np.log(t4((x[:,None]-pred)/np.hypot(x[:,None]/5,.20*pred)).clip(1.e-30)).sum(0)
 def evaluate(ix):
  l=ll[np.searchsorted(indices,ix)].sum(0).reshape(3,-1)
  val=logsumexp(l,axis=1)-select
  return val-val.max()
 return evaluate

def build():
 h,Y,sp,ids=data()
 hist,full,lim,*_=joblib.load(B/'observed.joblib')
 bank=np.load(B/'bank.npz')['flux'].transpose(1,2,0).copy()
 v=pd.read_csv(K/'visits.csv').query("arm=='H'").set_index('oid').loc[ids]
 streams=joblib.load(C/'streams.joblib')
 ev=pd.read_csv(C/'timed_events.csv').sort_values(['object_id','index'])
 cost={i:g.cost.to_numpy() for i,g in ev.groupby('object_id')}
 visits=[];frames=[];obs=[];ids_used=[]
 def add(o,d,dust,ll,scale=1.):
  a=d.copy();a[:,2:]/=10**(-.4*EXT[a[:,1].astype(int),None]*dust)
  frames.append(dict(oid=o,scale=scale,**shape(a),ll0=ll[0],ll1=ll[1],ll2=ll[2]))
  obs.append(dict(oid=o,view=len(frames)-1,**observe(a,ll)))
  return len(frames)-1
 for j,o in enumerate(ids):
  if j%250==0:print('Event',j,flush=True)
  a,_=streams[o];s=cost[o];H=np.fromstring(v.at[o,'selected'],sep=' ',dtype=int)
  assert len(s)==len(a) and np.all(np.diff(a[:,0])>=0) and H[0]==0
  np.testing.assert_array_equal(timing_h.choose(a,s,timing_h.MAIN)[0],H)
  direct=(a[:,4]==0)&np.isfinite(a[:,2])&(a[:,0]-a[0,0]<=90)
  use=np.flatnonzero(direct)
  np.testing.assert_allclose(a[use,:4],full[o])
  dust=h.at[o,'MWEBV'];ell=likelihood(bank,a,use,lim[o],dust)
  cache={}
  for arm in ['A','B','C','D','H0','F']:
   ix=H if arm=='H0' else np.arange(len(a)) if arm=='F' else schedule(arm,a,s,H)
   if len(arm)==1 and arm!='F':
    assert len(ix)<=7 and (s[ix[1:]]==30).all()
    # Removing future opportunities must leave every prior selection unchanged.
    for day in cfg['deadlines']:
     z=np.searchsorted(a[:,0]-a[0,0],day,side='right')
     assert np.array_equal(schedule(arm,a[:z],s[:z],H[H<z]),ix[ix<z])
   for day in cfg['deadlines'] if arm!='H0' else [90]:
    allix=ix[a[ix,0]-a[0,0]<=day]
    ok=allix[direct[allix]]
    if tuple(ok) not in cache:
     cache[tuple(ok)]=add(o,a[ok,:4],dust,ell(ok))
    if arm=='H0':np.testing.assert_array_equal(a[ok,:4],hist[o])
    visits.append(dict(oid=o,arm=arm,day=day,view=cache[tuple(ok)],attempts=len(allix)-1,
      seconds=s[allix[1:]].sum(),failed=sum(~np.isfinite(a[allix,2])),delayed=sum(a[allix,4]>0),
      slots=' '.join(map(str,allix)),visible=' '.join(map(str,ok))))
  for scale in (0.,.75,1.25):
   ll=evidence(bank,full[o],lim[o],dust*scale,a[0,0])[:3]
   add(o,full[o],dust*scale,ll,scale)
  if j%35==0:
   np.testing.assert_allclose(ell(use),evidence(bank,full[o],lim[o],dust,a[0,0])[:3],atol=1e-7)
 # Include observability for the dense historical reference sample as well.
 for o in h.index[~sp]:
  d=hist[o];dust=h.at[o,'MWEBV']
  ll=evidence(bank,d,lim[o],dust,d[0,0])[:3]
  a=d.copy();a[:,2:]/=10**(-.4*EXT[a[:,1].astype(int),None]*dust)
  ids_used.append(dict(oid=o,**observe(a,ll)))
 write(pd.DataFrame(ids_used),'dense_observability.csv')
 write(pd.DataFrame(visits),'visits.csv.gz');write(pd.DataFrame(obs),'observability.csv.gz')
 joblib.dump(pd.DataFrame(frames),out/'frames.joblib',compress=2)
 print('Views',len(frames),flush=True)
if __name__=='__main__':build()

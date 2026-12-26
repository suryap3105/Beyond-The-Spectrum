from lib4 import *
from passbands4 import correction
from scipy.linalg import cho_solve,solve_triangular
sys.path.insert(0,str(R/'v10_m'))
from light import shape
grid=np.array([-12.,-8.,-5.,-2.,0.,2.,5.,8.,12.,16.,20.,26.,34.,42.])
def kernel(d):
 return .82*np.exp(-.5*(d/13)**2)+.18*(1+abs(d)/3)*np.exp(-abs(d)/3)
def draw(v,days,rng,n):
 t,f,e=v[:,[0,2,3]].T
 scale=max(f.max(),np.median(e),.001)
 f=f/scale;e=e/scale
 K=kernel(t[:,None]-t)+np.diag(e**2+1e-5)
 X=kernel(t[:,None]-days)
 L=np.linalg.cholesky(K)
 H=solve_triangular(L,X,lower=True)
 mu=X.T@cho_solve((L,True),f)
 cov=kernel(days[:,None]-days)-H.T@H
 return (mu+rng.normal(size=(n,len(days)))@np.linalg.cholesky(cov+np.eye(len(days))*1e-7).T)*scale
def curve(o,d,ebv,zz,K):
 seed=int(hashlib.sha256(o.encode()).hexdigest()[:8],16)
 rng=np.random.default_rng(seed)
 d=d.astype(float).copy()
 d=d[np.isfinite(d).all(1)&(d[:,3]>0)]
 d=d[np.argsort(d[:,0])]
 dered=d.copy();dered[:,2:]*=10**(.4*ebv*np.array([3.3,2.29])[d[:,1].astype(int),None])
 ans=dict(oid=o,ebv=ebv,**shape(dered))
 d[:,0]-=d[0,0]
 g=d[d[:,1]==0];r=d[d[:,1]==1]
 if len(r)<2 or max(d[:,0])<2:return ans
 n=len(zz);days=np.arange(0,np.ceil(d[-1,0])+1)
 rv=draw(r,days,rng,n)
 # Exclude peaks in seasonal gaps. Record unbracketed mass.
 rr=np.min(abs(r[:,0,None]-days),axis=0)
 rv[:,rr>6]=np.nan
 peak=np.nanargmax(rv,axis=1)
 interior=(peak>r[:,0].min())&(peak<r[:,0].max())
 ans.update(peak_day=np.median(peak),peak_sd=np.std(peak),inside=interior.mean())
 tt=peak[:,None]+grid[None,:]*(1+zz[:,None])
 def sample(a,v):
  i=np.floor(tt).astype(int).clip(0,len(days)-2)
  fx=tt-i
  z=np.arange(n)[:,None]
  f=v[z,i]*(1-fx)+v[z,i+1]*fx
  lag=np.min(abs(tt[:,:,None]-a[:,0]),axis=2)
  good=(lag<=5)&(tt>=a[0,0]-1)&(tt<=a[-1,0]+1)&(f>0)
  return np.where(good,-2.5*np.log10(f.clip(1e-12)),np.nan)
 red=sample(r,rv)
 def report(name,a):
  ok=np.isfinite(a);ans[name+'_coverage']=ok.mean()
  if ok.sum()>=n*.40:
   ans[name],ans[name+'_lo'],ans[name+'_hi']=np.quantile(a[ok],[.5,.05,.95])
 def slope(v,low,high):
  x=grid[(grid>=low)&(grid<=high)];t=v[:,(grid>=low)&(grid<=high)]
  ok=np.isfinite(t);mu=(ok*x).sum(1)/ok.sum(1).clip(1)
  centered=(x-mu[:,None])*ok
  width=np.where(ok,x,-100).max(1)-np.where(ok,x,100).min(1)
  return np.where((width>=.6*(high-low))&(ok.sum(1)>=3)&interior,np.nansum(centered*t,1)/(centered**2).sum(1).clip(.0001),np.nan)
 rise=slope(red,-12,0);dec=slope(red,5,20);late=slope(red,20,42)
 report('red_rise',rise);report('red_decline',dec);report('red_late',late)
 report('flatten',dec-late);report('asymmetry',-rise-dec)
 if len(g)<2:return ans
 blue=sample(g,draw(g,days,rng,n))
 mw=np.maximum(0,rng.normal(ebv,.1*ebv+.003,n))
 color=blue-red-(3.3-2.29)*mw[:,None]
 report('cooling',slope(blue,-12,0)-rise)
 for tag,c in [('obs',color),('rest',color+K)]:
  pre=slope(c,-12,0);mid=slope(c,-5,5);post=slope(c,5,20)
  report(tag+'_C',np.where(interior,c[:,4],np.nan))
  report(tag+'_rise',pre);report(tag+'_mid',mid);report(tag+'_post',post);report(tag+'_dv',mid-post)
 return ans
def main():
 lock_data();z,K=correction(grid)
 print('template draws',len(z),flush=True)
 h=table(R/'v101s/results/joint_parents.csv')
 _,full,*_=joblib.load(N/'observed.joblib')
 small=joblib.load(R/'v101_102j/views.joblib')
 m,f=cohort()
 steps=pd.read_csv(T/'H_visits.csv').groupby('oid').step.apply(list)
 rows=[]
 for j,o in enumerate([*h.index,*m.index]):
  ext=o in m.index
  b=m.at[o,'ebv'] if ext else h.at[o,'MWEBV']
  a=f[o] if ext else full[o];s=a[steps[o]] if ext else small[o]['H']
  u=curve(o,a,b,z,K)
  rows.append(dict(arm='full',**u))
  rows.append(dict(arm='H',**(u if np.array_equal(a,s) else curve(o,s,b,z,K))))
  if j%800==0:print(j,flush=True)
 q=pd.DataFrame(rows);save(q,'trajectories.csv.gz')
 print(q.groupby('arm')[['rest_C','rest_mid','rest_post','rest_dv','flatten']].count())
if __name__=='__main__':main()

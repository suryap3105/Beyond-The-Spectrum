"""Research only. A two-library model comparison conditional on CC, with unsupported axes withheld."""
from base5 import *
from scipy.special import log_ndtr,softmax
from features5 import construct
from observability5 import stats
def quant(x,w,p):
 i=np.argsort(x);return x[i[np.searchsorted(np.cumsum(w[i])/w.sum(),p).clip(0,len(x)-1)]]
def run():
 h,full,small,lim=construct()
 # Conditional science audit only. No class selection inside the two-library likelihood.
 h=h[h.truth!='Ia']
 m=pd.read_csv(O/'physical_grid.csv')
 a=np.load(O/'bank.npz');time=a['time']
 # Equal library weights. Share prior weight between siblings.
 stripped=m.grid.ne('SNEC').values
 g=m.groupby('group').model.transform('size').values
 prior=1/g;prior[stripped]/=prior[stripped].sum();prior[~stripped]/=prior[~stripped].sum()
 # Fixed observer-frame design per trigger. Explosion before trigger, dust and redshift uncertain.
 bank=a['bank'];par=a['par'];z=par[:,0]
 rng=np.random.default_rng(5512)
 ages=np.array([5,10,16,23,30]);n=len(m)
 zi,mi,ai=np.indices((len(z),n,len(ages))).reshape(3,-1)
 # Distance scatter and MW uncertainty drawn per scenario. Common nuisance draws between templates.
 dm=rng.normal(0,.18,(len(z),len(ages)))[zi,ai]
 mw=rng.normal(0,1,(len(z),len(ages)))[zi,ai]
 p0=np.log(prior[mi]);se=stripped[mi]
 prop=m[['Msum','MNi','MHe','vmax']].to_numpy()[mi]
 pk=time[bank[:,:,:,1].argmax(axis=2)][zi,mi]-ages[ai]
 out=[];checks=[]
 for j,(o,r) in enumerate(h.iterrows()):
  ebv=float(table_ebv[o])
  def pred(t,b):
   # Grid ends at rest day 78. All visits past observer day 45 are excluded.
   phase=ages[ai]+t/(1+z[zi]);k=np.floor(phase-time[0]).astype(int).clip(0,len(time)-2)
   x=bank[zi,mi,k,b];y=bank[zi,mi,k+1,b]
   dust=np.maximum(0,ebv+mw*(.1*ebv+.003))*[3.30,2.29][b]
   return (x+(y-x)*(phase-time[0]-k).clip(0,1))*10**(-.4*(dm+dust))
  for arm,d in [('H',small[o]['H']),('full',full[o])]:
   t0=r.trigger
   d=d[np.isfinite(d[:,:4]).all(1)&(d[:,3]>0)&(d[:,0]-t0<=45.000001)]
   fit=d[d[:,0]-t0<=14];test=d[d[:,0]-t0>14]
   if not len(fit):
    out.append(dict(oid=o,arm=arm,n=0,status='unobserved'));continue
   ll=np.zeros_like(p0)
   for t,b,f,e in fit[:,:4]:
    v=pred(t-t0,int(b));s=np.hypot(e,.22*v)
    ll+=-.5*((f-v)/s)**2-np.log(s)
   ul=0
   # Pre-trigger 5-sigma limits only in the full archive. No likelihood for missing observations or unsupported early phases.
   if arm=='full':
    for t,b,l in lim[o]:
     if not -30<=t<0 or not l>0:continue
     ph=ages[ai]+t/(1+z[zi]);v=pred(t,int(b))
     prob=log_ndtr((l-v)/np.hypot(l/5,.22*v))
     ll+=np.where(ph>=5,prob,0);ul+=1
   w=softmax(ll+p0);alt=softmax(ll+p0+np.log(np.where(se,2.,1.))-.5*par[zi,1]/.22)
   W=w[se];W=softmax((ll+p0)[se])
   s=dict(oid=o,arm=arm,n=len(fit),limits=ul,nlater=len(test),P_SNEC=w[~se].sum(),P_SE=w[se].sum(),P_SE_alt=alt[se].sum(),peak_since_trigger=quant(pk,w,.5),
    peak_low=quant(pk,w,.05),peak_high=quant(pk,w,.95),ESS=1/(w@w),nearest=m.model.iloc[mi[ll.argmax()]],status='unvalidated CC grid',H_retention='unresolved',He_lines='unknown',CSM='unknown',Ek='unresolved',v_photosphere='unresolved')
   vals=prop[se]
   for k,param in enumerate(['Msum','MNi','MHe','vmax']):
    x=vals[:,k]
    s[param+'_low'],s[param+'_med'],s[param+'_high']=quant(x,W,np.array([.05,.5,.95]))
    # Secondary prior inversely weighted by mass scale.
    s[param+'_alt']=quant(x,W/vals[:,0],.5)
   cen=vals-W@vals;cov=(cen.T*W)@cen;sd=np.sqrt(np.diag(cov))
   for a1,a2,nm in [(0,1,'sum_Ni'),(0,2,'sum_He'),(0,3,'sum_vmax'),(1,2,'Ni_He')]:
    s['corr_'+nm]=cov[a1,a2]/(sd[a1]*sd[a2]) if min(sd[a1],sd[a2])>1.e-6 else np.nan
   if len(test):
    # Posterior predictive draws, including template discrepancy and measurement errors.
    ii=rng.choice(len(w),500,p=w)
    for t,b,f,e in test[:,:4]:
     v=pred(t-t0,int(b))[ii];v+=rng.normal(size=len(ii))*np.hypot(e,.22*v)
     l,c,u=np.percentile(v,[5,50,95])
     checks.append(dict(oid=o,arm=arm,day=t-t0,band=b,flux=f,sigma=e,median=c,lo=l,hi=u,covered=l<=f<=u,abs_error_sigma=abs(f-c)/e))
   out.append(s)
  if j%150==0:print(j,flush=True)
 f=pd.DataFrame(out);write(f,'physical_posteriors.csv');q=pd.DataFrame(checks);write(q,'predictive_checks.csv.gz')
 records=[]
 for arm,a in f.groupby('arm'):
  b=a.set_index('oid').join(h[['truth','role']]);b=b[(b.role=='crossfit')&(b.truth!='Ia')]
  c=q[(q.arm==arm)&q.oid.isin(b.index)].groupby('oid')[['covered','abs_error_sigma']].mean()
  records.append(dict(arm=arm,ppc_parents=len(c),coverage90=c.covered.mean(),median_error_sigma=c.abs_error_sigma.median(),sensitivity=(b.P_SE-b.P_SE_alt).abs().mean(),**stats(b.truth=='Ibc',b.P_SE.fillna(-1))))
 print(records);write(records,'physical_checks.csv')
if __name__=='__main__':
 table_ebv=table(R/'v101s/results/joint_parents.csv').MWEBV
 run()

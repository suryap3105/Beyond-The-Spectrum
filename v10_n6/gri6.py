"""Separate DES experiment. No fitting, model selection or threshold tuning on DES."""
from core6 import *
from roster6 import HEAD,PHOT
from passbands4 import filters,template
from astropy.io import fits
from scipy.special import logsumexp
import re
sys.path.insert(0,str(D))
from observability5 import stats
def library():
 obs=[]
 for b in 'gri':
  t=(S/('des_'+b+'.xml')).read_text()
  w=np.array(re.findall(r'<TD>\s*([-\d.Ee+]+)\s*</TD>',t),float).reshape(-1,2)
  assert len(w)>50 and w[:,1].max()>0
  obs.append(w)
 info=pd.read_csv(R/'v101_102l/templates.csv')
 z=np.repeat([.025,.075,.15,.25,.35,.45],2)
 av=np.tile([.05,.55],6)
 bank=[];lab=[]
 for r in info.itertuples():
  t,w,f,*_=template(r.name);fs=np.stack([f@v.T for v in filters(w,obs,z,av)],2)
  for j in range(len(z)):
   # Observer-frame curves aligned to trial trigger phases. Normalize one amplitude across bands.
   t0=t[fs[:,j,1].argmax()]
   x=(t-t0)*(1+z[j]);g=np.arange(-40.,121.)
   p=np.array([np.interp(g,x,c) for c in fs[:,j].T])
   p*=np.clip(1+(g-x.min())/6,0,1)**2*np.exp(-np.maximum(0,g-x.max())/45)
   bank.append(p/p.max());lab.append(r.family if r.family in ['Ia','II'] else 'Ibc')
 return np.array(bank),np.array(lab)
def score(a,bank,lab,dust):
 t=a[:,0];b=a[:,1].astype(int);f=a[:,2];e=np.hypot(a[:,3],.15*np.abs(f))
 dt=np.rint(t[None,:]-np.arange(-24,37,4)[:,None]).astype(int)
 v=bank[:,b,dt+40]*10**(-.4*dust*np.array([3.19,2.14,1.57])[b])
 u=(v/e).reshape(-1,len(t));y=f/e
 loss=(y@y-(u@y).clip(0)**2/(u*u).sum(1).clip(1.e-24)).reshape(len(bank),-1)
 terms=[logsumexp(-.5*loss[lab==k])-np.log(loss[lab==k].size) for k in ['Ia','II','Ibc']]
 a,b,c=terms;return dict(CC=np.logaddexp(b,c)-a,envelope=c-b,Ibc=c-np.logaddexp(a,b))
def ri(a):
 g=a[(a[:,1]==1)&(a[:,2]>3*a[:,3])];i=a[(a[:,1]==2)&(a[:,2]>3*a[:,3])]
 pts=[];seen=set()
 for t,_,f,e in i:
  if not len(g):continue
  j=np.abs(g[:,0]-t).argmin()
  if j in seen or abs(g[j,0]-t)>1:continue
  pts.append((t,-2.5*np.log10(g[j,2]/f),1.086*np.hypot(e/f,g[j,3]/g[j,2])));seen.add(j)
 d=dict(pairs=len(pts))
 if pts:d.update(ri=pts[0][1],ri_error=pts[0][2])
 if len(pts)>1 and pts[-1][0]-pts[0][0]>=5:d.update(delta_ri=pts[-1][1]-pts[0][1],delta_error=np.hypot(pts[0][2],pts[-1][2]))
 if len(i):
  v=i[i[:,2].argmax():]
  if len(v)>=3 and np.ptp(v[:,0])>=10:
   mag=-2.5*np.log10(v[:,2]);d['i_decline']=np.polyfit(v[:,0],mag,1)[0]
   if len(v)>=5 and np.ptp(v[:,0])>=20:
    k=len(v)//2
    if min(np.ptp(v[:k+1,0]),np.ptp(v[k:,0]))>4:d['i_flattening']=np.polyfit(v[:k+1,0],mag[:k+1],1)[0]-np.polyfit(v[k:,0],mag[k:],1)[0]
 return d
def arms(a,price):
 gr=np.flatnonzero(a[:,1]!=2);full=np.arange(len(a))
 out={'C1':gr,'C2':full}
 ii=np.flatnonzero(a[:,1]==2)
 if len(ii)<2:return out
 # Complete epochs only. No flux, redshift or classification used to choose visits.
 trip=[];used=set()
 for i in ii:
  pair=[]
  for band in [0,1]:
   x=gr[a[gr,1]==band];j=x[np.argmin(abs(a[x,0]-a[i,0]))]
   if abs(a[j,0]-a[i,0])<=1 and j not in used:pair.append(j)
  if len(pair)==2:
   trip.append(pair+[i]);used.update(pair)
 if len(trip)>=2:
  out['C3']=np.sort(np.ravel(np.array(trip)[:,:2]));out['matched_gri']=np.sort(np.ravel(trip))
 # Equal number of survey measurements and same trigger, retain phase spread.
 def spaced(ix,n):return ix[np.rint(np.linspace(0,len(ix)-1,n)).astype(int)]
 def plan(num):
  return np.sort(np.hstack([spaced(np.flatnonzero(a[:,1]==k),v) for k,v in enumerate(num)]))
 count=np.bincount(a[:,1].astype(int),minlength=3);l=int(sum(count[:2]));options=[]
 for g in range(1,count[0]+1):
  for r in range(1,count[1]+1):
   i=l-g-r
   if 1<=i<=count[2]:options.append((g,r,i))
 if options:out['count_gri']=plan(min(options,key=lambda p:np.std(p)))
 # Equal nominal integration time. Require at least one visit in each included band.
 c=price.astype(int);costs={}
 for g in range(1,count[0]+1):
  for r in range(1,count[1]+1):
   amount=g*c[0]+r*c[1]
   costs[amount]=(g,r,0)
 candidates=[]
 for delta,(g,r,_) in costs.items():
  for i in range(1,count[2]+1):
   budget=delta+i*c[2]
   if budget in costs:candidates.append((budget,-np.std([g,r,i]),(g,r,i)))
 if candidates:
  best,_,pick=max(candidates);out['budget_gr']=plan(costs[best]);out['C4']=plan(pick)
  assert c@np.array(pick)==best
 return out
def run():
 lock('des_prelabel',[O/'des_roster.csv',O/'des_visits.csv.gz',W/'roster6.py',HEAD,PHOT,S/'DES-SN5YR_DIFFIMG.README',*S.glob('des_*.xml')])
 lock('gri_policy',[W/'gri6.py',O/'des_prelabel.json',W/'design.md'])
 bank,lab=library()
 m=table(O/'des_roster.csv')
 # Only resolve spectroscopy after the complete light-curve roster and scoring procedure are frozen.
 with fits.open(HEAD) as h:
  data=h[1].data
  index=np.flatnonzero(m.eligible.values)
  m.loc[m.eligible,'code']=data['SNTYPE'][index].astype(int)
  m.loc[m.eligible,'redshift']=data['REDSHIFT_FINAL'][index].astype(float)
 m['branch']=m.code.map({1:'Ia',4:'Ia_pec',23:'IIb',29:'II',32:'Ib',33:'Ic',39:'Ibc_unspecified'})
 m['truth']=m.code.map({1:'Ia',4:'Ia',23:'II',29:'II',32:'Ibc',33:'Ibc',39:'Ibc'})
 m['spectrum']='catalogue tag only';m['z_source']='DES REDSHIFT_FINAL, audit only'
 m['classification_time']=np.nan
 save(m.reset_index(),'des_registry.csv')
 print(pd.crosstab(m.pool,m.branch),flush=True)
 q=m.dropna(subset=['truth'])
 vis=pd.read_csv(O/'des_visits.csv.gz');rows=[];observed=[]
 for o,u in vis[vis.oid.isin(q.index)].groupby('oid'):
  r=q.loc[o];a=np.c_[u.mjd-r.trigger,u.band.map('gri'.index),u.flux,u.sigma]
  field=u.field.iloc[0];price=np.array([600,1200,1800]) if field.endswith(('C3','X3')) or field.upper()=='DEEP' else np.array([175,150,200])
  observed.append(dict(oid=o,field=field,pool=r.pool,truth=r.truth,branch=r.branch,z=r.redshift,**ri(a)))
  for arm,ix in arms(a,price).items():
   rows.append(dict(oid=o,pool=r.pool,truth=r.truth,branch=r.branch,matched=r.matched,arm=arm,nominal_seconds=price[a[ix,1].astype(int)].sum(),n=len(ix),idx=' '.join(map(str,ix)),**score(a[ix],bank,lab,r.ebv)))
 save(rows,'des_scores.csv');save(observed,'i_features.csv')
 results=[];sub=[];x=pd.DataFrame(rows)
 for pool,g in x.groupby('pool'):
  for first,second,mode in [('C1','C2','availability'),('C1','C2','matched'),('C3','matched_gri','time'),('C1','count_gri','visits'),('budget_gr','C4','nominal_seconds')]:
   u=g if mode=='availability' else g[g.matched]
   common=sorted(set(u[u.arm==first].oid)&set(u[u.arm==second].oid))
   if not common:continue
   for task in ['CC','Ibc','envelope']:
    vals=[]
    for arm in (first,second):
     pair=u[u.arm==arm].set_index('oid').loc[common]
     w=pair[pair.truth!='Ia'] if task=='envelope' else pair
     y=(w.truth!='Ia' if task=='CC' else w.truth=='Ibc').values
     v=stats(y,w[task].values);vals.append(v)
     if task=='Ibc':
      for b in BUD:
       calls=rankcall(w[task].values,y,b)
       for k,c in w.groupby('branch'):
        sub.append(dict(pool=pool,mode=mode,arm=arm,branch=k,budget=b,n=len(c),selected=sum(calls[w.index.isin(c.index)])))
     results.append(dict(pool=pool,mode=mode,arm=arm,task=task,mean_nominal_seconds=w.nominal_seconds.mean(),mean_visits=w.n.mean(),**v))
    for k in ['AP','AUC','recall32','recall56']:results[-1]['delta_'+k]=vals[1].get(k,np.nan)-vals[0].get(k,np.nan)
 save(results,'gri_comparison.csv');save(sub,'gri_subtypes.csv')
 print(pd.DataFrame(results).query("task=='Ibc'").reindex(columns=['pool','mode','arm','n','positives','AP','TP32','TP56']).round(3).to_string(index=False))
if __name__=='__main__':run()

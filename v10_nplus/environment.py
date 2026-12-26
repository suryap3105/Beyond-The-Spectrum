"""Only archive context. Never feed this panel to the scheduler or the classifier."""
from nplus_common import *
from astropy.io import fits
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sdss import batches
import hashlib
src=D/'sources'
def table(name):
 return pd.concat([pd.read_csv(p,comment='#',dtype={'id':str}) for p in sorted((src/name).glob('*.csv.gz'))],ignore_index=True).drop_duplicates()
def site_flux(f):
 # Centred 1.5 arcsec aperture without additional sky subtraction on sky-subtracted coadds.
 with fits.open(f) as im:
  assert im[0].header['BANDS']=='grz'
  d=im[0].data;w=im[1].data
  assert np.allclose([im[0].header['CRPIX1'],im[0].header['CRPIX2']],24.5)
  y,x=np.indices(d.shape[1:]);sel=np.hypot(x-23.5,y-23.5)*.262<=1.5
  count=sel.sum()
  z={}
  for i,k in enumerate('grz'):
   mask=sel&(w[i]>0)&np.isfinite(d[i])
   if mask.sum()!=count:continue
   tot=d[i,mask].sum()
   se=np.sqrt((1./w[i,mask]).sum())
   z['sn_'+k]=tot/se
   if tot>5*se:z['mu_'+k]=22.5-2.5*np.log10(tot/(count*.262**2))
  return dict(oid=f.name.split('.')[0],**z)

def panel(h):
 g=pd.read_csv(S/'hosts.csv',dtype={'galaxy':str,'specid':str},low_memory=False,index_col=0).loc[h.index]
 a=pd.read_csv(B/'hosts.csv',index_col=0,dtype={'galaxy':str}).loc[h.index]
 assert (a.galaxy[a.active]==g.galaxy[a.active]).all()
 a['specid']=g.specid
 for name in ('stellar','age','line'):
  b=table(name).set_index('id')
  assert b.index.is_unique
  a=a.join(b,on='specid')
 a['mass']=a.mass.where(a.mass.between(5,13))
 a['ssfr']=a.ssfr.where(a.ssfr.between(-15,-6))
 a['sfr']=a.sfr.where(a.sfr.between(-8,5))
 a['dn']=a.dn.where(a.dn.between(.5,3)&a.dnerr.between(0,.2))
 a['separation']=g.sep
 a['fibre_at_site']=g.sep.le(1.5)&g.specid.notna()
 a['site_dn']=a.dn.where(a.fibre_at_site)
 # Star-forming side of the Kauffmann BPT cut, with positive line fluxes. Observed intensity is a proxy.
 good=(a[['ha','hb','nii','oiii','hae']]>0).all(1)&(a.ha>3*a.hae)
 x=np.log10((a.nii/a.ha).where(good));y=np.log10((a.oiii/a.hb).where(good))
 sf=good&(x<.05)&(y<.61/(x-.05)+1.3)
 a['site_ha']=np.log10((a.ha/(np.pi*1.5**2)).where(sf&a.fibre_at_site))
 a['rival']=g.rival_weight;a['null']=g.null_weight
 c=pd.read_csv(S/'candidates.csv.gz',usecols=['object_id','sep','rank'])
 a['nearby']=c[(c.sep<=15)&(c['rank']>1)].groupby('object_id').size().reindex(h.index,fill_value=0)
 # A radial average through the supernova, distinct from an aperture on the site.
 bins=[.23,.68,1.03,1.76,3,4.63,7.43,11.42,18.2,28.2,44.21,69,107.81,168.2,263]
 a['bin']=np.searchsorted(bins,g.sep)
 b=table('profile')
 for j,k in [(1,'g'),(2,'r')]:
  sub=b[(b.band==j)&(b.profMean>3*b.profErr)&(b.profErr>0)].set_index(['id','bin'])
  a=a.join((22.5-2.5*np.log10(sub.profMean)).rename('ring_'+k),on=['galaxy','bin'])
 a['ring_gr']=a.ring_g-a.ring_r
 f=pd.DataFrame([site_flux(p) for p in sorted((src/'site').glob('*.fits.gz'))]).set_index('oid')
 a=a.join(f);a['site_gr']=a.mu_g-a.mu_r;a['site_gz']=a.mu_g-a.mu_z
 a['fold']=h.fold
 # Inactive links cannot supply any host measurement in the experiment.
 assert not a.loc[a.active,'galaxy'].duplicated().any()
 a.index.name='oid'
 write(a.reset_index(),'host_context.csv')
 return a

def ci(y,x,z):
 rng=np.random.default_rng(1739)
 u=x[y];v=x[~y];p=z[y];q=z[~y]
 def auc(a,b):
  n=len(a)
  return (rankdata(np.r_[a,b])[:n].sum()-n*(n+1)/2)/(n*len(b))
 diff=[]
 for _ in range(900):
  i=rng.integers(len(u),size=len(u));j=rng.integers(len(v),size=len(v))
  diff.append(auc(p[i],q[j])-auc(u[i],v[j]))
 return np.quantile(diff,[.025,.975])

def within(y,x,z,fold):
 # Pool only comparable pairs from the same held-out rotation.
 rng=np.random.default_rng(1739)
 sums=np.zeros((901,2));n=0
 for k in np.unique(fold):
  p=np.flatnonzero((fold==k)&y);q=np.flatnonzero((fold==k)&~y)
  if not len(p) or not len(q):continue
  i=np.vstack((p,rng.choice(p,(900,len(p)))))
  j=np.vstack((q,rng.choice(q,(900,len(q)))))
  n+=len(p)*len(q)
  for t,s in enumerate([x,z]):
   sums[:,t]+=(s[i][:,:,None]>s[j][:,None,:]).sum((1,2))+.5*(s[i][:,:,None]==s[j][:,None,:]).sum((1,2))
 sums/=n
 lo,hi=np.quantile(sums[1:,1]-sums[1:,0],[.025,.975])
 return dict(within_base=sums[0,0],within_augmented=sums[0,1],within_low=lo,within_high=hi,pairs=n)

def test(h,Y,sp,a):
 base=['gr','ri','rmag','radius']
 pos=['offset','confidence','nearby','rival']
 r=[];pred=[]
 for key,b,c in [('position',base,pos),('mass_ssfr',base+pos,['mass','ssfr']),
      ('fibre',base+pos+['mass','ssfr'],['dn']),('annulus',base+pos,['ring_r','ring_gr']),
      ('site',base+pos,['mu_r','site_gr']),('site_vs_ring',base+pos+['ring_r','ring_gr'],['mu_r','site_gr']),
      ('site_vs_stellar',base+pos+['mass','ssfr'],['mu_r','site_gr']),
      ('site_z',base+pos+['z'],['mu_r','site_gr']),
      ('site_colour',base+pos+['z','mu_r'],['site_gr'])]:
  # Same complete cases on both sides, common original roles, same model.
  keep=(a.active&a[b+c].notna().all(1)&sp).values
  for endpoint in ['CC','Ibc_vs_II']:
   use=keep if endpoint=='CC' else keep&(Y!=0)
   ispos=(Y!=0) if endpoint=='CC' else (Y==2)
   y=ispos[use]
   row=dict(feature=key,endpoint=endpoint,n=len(y),positive=sum(y),ibc=sum(Y[use]==2))
   if min(sum(y),sum(~y))<5:r.append(row);continue
   pp=np.full((len(a),2),np.nan)
   for k in range(5):
    tr,ca,th,te=roles(k,h)
    # All non-test folds for standalone diagnostics only. No calibration or threshold selection.
    tr=np.flatnonzero(use&(a.fold!=k).to_numpy());te=te[use[te]]
    assert set(a.galaxy.iloc[te]).isdisjoint(a.galaxy.iloc[tr])
    if not len(te) or len(np.unique(ispos[tr]))<2:continue
    for i,names in enumerate([b,b+c]):
     X=a[names].values
     lr=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=400))
     pp[te,i]=lr.fit(X[tr],ispos[tr]).predict_proba(X[te])[:,1]
   x,z=pp[use].T
   if np.isfinite(pp[use]).all():
    lo,hi=ci(y,x,z)
    row.update(base=roc_auc_score(y,x),augmented=roc_auc_score(y,z),low=lo,high=hi,
              **within(y,x,z,a.fold.to_numpy()[use]))
    pred.append(pd.DataFrame(dict(oid=a.index[use],feature=key,endpoint=endpoint,baseline=x,added=z)))
   r.append(row)
 write(pd.concat(pred),'context_predictions.csv')
 df=pd.DataFrame(r);write(df,'environment.csv');print(df.round(3).to_string(index=False))
if __name__=='__main__':
 h,Y,sp,ids=data()
 a=panel(h)
 b=a.loc[ids].query('active')
 print(len(b),b[['mass','ssfr','dn','site_dn','site_ha','ring_gr','mu_r','site_gr']].count().to_dict())
 print('batches',[(x[0][0],len(x),len(list((src/x[0][0]).glob('*.csv.gz')))) for x in batches()])
 test(h,Y,sp,a)

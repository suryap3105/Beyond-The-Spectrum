"""Locked scorer on additional archived exposures. These files have no live delivery times."""
import model
from build import *
from interventions import more_near
from itertools import combinations
import tempfile,shutil
def find_controls(z):
 # All subsets include discovery and a common terminal measurement. Compare equal-sized sets with equal filter totals.
 for j in range(3,len(z)):
  pp=pairs(z[:j+1])
  if len(pp)<2:continue
  for n in (4,5,6):
   if n>j:continue
   alt={}
   for ix in combinations(range(1,j),n-2):
    ind=(0,)+ix+(j,)
    v=z[list(ind)]
    if not (len(pairs(v))>=1):continue
    paired=bool(observe(v,np.zeros(3))['repeat'])
    alt.setdefault((int(v[:,1].sum()),paired),[]).append(ind)
   best=None
   for (total,good),choices in alt.items():
    if not good or not (total,False) in alt:continue
    for i in choices:
     for k in alt[(total,False)]:
      dif=set(i)-set(k)
      if len(dif)!=1:continue
      x=next(iter(dif));y=next(iter(set(k)-set(i)))
      cost=abs(z[x,0]-z[y,0])+abs(np.log((z[x,2]/z[x,3])/(z[y,2]/z[y,3])))
      if best is None or cost<best[0]:best=(cost,i,k)
   if best:return [('equal_with',z[list(best[1])]),('equal_without',z[list(best[2])])]
 return []
def additional():
 h,Y,sp,ids=data();_,full,lim,*_=joblib.load(N/'observed.joblib')
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 b=pd.read_csv(S/'forced.csv')
 b=b[b.mag.between(0,40,inclusive='neither')&b.e_mag.between(0,.362,inclusive='neither')&b.procstatus.eq(0)&b.sciinpseeing.between(.1,5)&
     b.isdiffpos.eq(1)&~b.dubious.eq(True)].sort_values('mjd').drop_duplicates(['oid','pid','fid'])
 views=[];epoch=[]
 for o,v in b.groupby('oid'):
  if not o in full:continue
  v=v[np.linalg.norm(sky(v)-sky(h.loc[[o]]),axis=1)*206265<=3]
  d=full[o];f=10**(.4*(27.5-v.mag))
  q=np.c_[v.mjd,v.fid-1,f,f*.4*np.log(10)*v.e_mag]
  q=more_near(q[(q[:,2]>=3*q[:,3])&(q[:,0]>=d[0,0])&(q[:,0]<=d[0,0]+90)],d)
  if not len(q):continue
  z=np.vstack([d,q]);z=z[z[:,0].argsort()]
  ctrl=find_controls(z) if observe(d,np.zeros(3))['repeat']==0 else []
  for key,z0 in [('original',d),('plus_forced',z)]+ctrl:
   views.append(dict(kind=key,day=90,phase='intervention',**pack(o,z0,h.at[o,'MWEBV'],bank,lim[o])))
   for t,band,val,se in z0:epoch.append(dict(oid=o,kind=key,mjd=t,band=band,flux=val,error=se))
 write(pd.DataFrame(epoch),'forced_epochs.csv')
 for o,r in table(S/'challenge.csv').iterrows():
  p=S/'dr2phot'/(o+'.csv.gz')
  if not p.exists():continue
  a=pd.read_csv(p,comment='#',sep=r'\s+')
  a=a[a['filter'].isin(['ztfg','ztfr'])&a.flag.eq(0)&a.flux_err.gt(0)&(a.flux>=5*a.flux_err)].sort_values('mjd')
  if len(a)<2:continue
  scale=10**(.4*(27.5-a.ZP))
  d=np.c_[a.mjd,a['filter'].eq('ztfr').astype(int),a.flux*scale,a.flux_err*scale]
  d=d[d[:,0]<=d[0,0]+90]
  if len(d)<2:continue
  views.append(dict(kind='dr2_photometry',day=90,phase='external',**pack(o,d,float(r.ebv),bank)))
 return pd.DataFrame(views)
def run():
 extra=additional()
 # Isolate the predictions from the sealed run. Keep the original identity for every added measurement.
 scratch=O/'supplement';scratch.mkdir(exist_ok=True)
 shutil.copyfile(O/'taxonomy.csv',scratch/'taxonomy.csv')
 old=joblib.load(O/'views.joblib')
 if 'object_id' in old:old.oid=old.oid.fillna(old.object_id)
 joblib.dump(pd.concat([old,extra],ignore_index=True),scratch/'views.joblib',compress=2)
 model.O=scratch
 def write_local(x,n):x.to_csv(scratch/n,index=False)
 model.write=write_local
 a=model.fit()
 ref=pd.read_csv(O/'scores.csv.gz')
 common=a[a.kind.isin(ref.kind.unique())]
 np.testing.assert_allclose(common.sub_Ibc,ref.sub_Ibc,atol=1.e-7)
 c=a[a.kind.isin(extra.kind.unique())&a.role.eq('evaluation')].copy()
 c['parent']=c.oid.map(table(O/'taxonomy.csv').parent)
 write(c,'forced_scores.csv')
 print(c[['parent','kind','n','sub_Ia','sub_II','sub_Ibc','static56']].to_string(index=False))
 g=a[a.role.eq('external')].groupby('oid')[['broad_Ibc','sub_Ibc','static56','static32']].mean()
 g['type']=table(S/'challenge.csv').type
 for key in ['sub','broad']:g[key+'_call']=g[key+'_Ibc']>=g.static56
 write(g.reset_index(),'forced_DR2.csv')
 print(g.groupby('type').agg({'broad_call':'sum','sub_call':'sum','sub_Ibc':['size','median'],'broad_Ibc':'median'}))
if __name__=='__main__':run()

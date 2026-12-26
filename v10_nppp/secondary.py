"""Separate retrospective sensitivity to ordinary Ib/Ic cases from an earlier identity-only registry."""
from paired import *
from measure import contrasts
from trajectory import derive
import common,secondary_fetch as sec,paired,transfer,forecast,replay_extra
def score_secondary():
 oldcache=common.cache
 common.cache=sec.cache;common.batches=sec.batches;common.download=sec.download
 m,curves=histories();common.cache=oldcache
 assert m.truth.eq('Ibc').all() and m.branch.isin(['Ib','Ic']).all()
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 views=[];audit=[];details=[];deriv=[]
 gen=np.random.default_rng(402)
 for o,d in curves.items():
  r=m.loc[o]
  for row in derive(o,d,r.ebv,pd.to_numeric(r.redshift,errors='coerce'),gen,details):
   deriv.append(dict(**row,branch=r.branch))
  def add(kind,v,t=90):views.append(dict(kind=kind,phase='external',day=t,**pack(o,v,r.ebv,bank)))
  for day in days:add('chron',d[d[:,0]-d[0,0]<=day],day)
  for k,a,b,extra in contrasts(d):
   add(k+'_a',a);add(k+'_b',b)
   audit.append(dict(kind=k,oid=o,domain='test',na=len(a),nb=len(b),end_a=a[-1,0],end_b=b[-1,0],**extra))
   if k=='prefix':
    j=len(a)
    for day in days:
     v=d[d[:,0]-d[0,0]<=day]
     if len(v)>j:add('removed',np.delete(v,j,0),day)
 save(pd.DataFrame(deriv),'extra_trajectories.csv')
 save(m.reset_index(),'extra_parents.csv');save(pd.DataFrame(audit),'new_contrasts.csv')
 model.write=lambda *args:None
 q=model.fit(pd.DataFrame(views))
 save(q[q.role.eq('external')],'extra_rotations.csv.gz')
def combine(root):
 v=read('extra_rotations.csv.gz')
 def union(file,df):
  a=pd.read_csv(root/file)
  save(pd.concat([a,df],ignore_index=True),file)
 union('panel.csv',read('extra_parents.csv'))
 union('measurements.csv.gz',v[v.kind.ne('removed')])
 union('extra.csv.gz',v[v.kind.eq('removed')])
 union('contrasts.csv.gz',read('new_contrasts.csv'))
if __name__=='__main__':
 freeze()
 root=out;folder=root/'sensitivity';folder.mkdir(exist_ok=True)
 for mod in (common,paired,transfer,forecast,replay_extra):mod.out=folder
 if 'analyse' not in sys.argv:score_secondary()
 combine(root)
 paired.main();replay_extra.replay();forecast.forecast();transfer.main()

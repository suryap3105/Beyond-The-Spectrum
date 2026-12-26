from lib4 import *
def check():
 lock_data()
 for label in ['prescore','reader']:
  for filename,value in json.loads((D4/(label+'.json')).read_text()).items():
   assert sha(R/filename)==value,filename
 t=table(T/'roster.csv');h=table(T/'roles.csv')
 assert len(t)==962 and set(t.index).isdisjoint(h.index) and set(t.parent).isdisjoint(h.parent)
 assert not t.V11_eligible.any()
 assert set(h.parent[h.role.eq('case')])==set(cases)
 assert not h.query("role in ['crossfit','cal','cut']").shared_host.any()
 assert h.parent.is_unique
 assert not set(t.index)&set(table(Q/'sensitivity/panel.csv').index)
 assert not set(t.index)&set(table(PP/'results/validation_parents.csv').index)
 z=pd.read_csv(T/'visits.csv.gz')
 assert set(z.oid)==set(t.index)
 assert np.all((z.mjd-z.oid.map(t.trigger)).between(-1e-5,90.00001)) and z.mjd.max()<61375
 assert t.n.eq(z.groupby('oid').size().reindex(t.index)).all()
 w=pd.read_csv(T/'H_visits.csv')
 assert w.groupby('oid').size().max()<=7
 assert w.step.lt(w.oid.map(t.n)).all()
 r=pd.read_csv(T/'rotation_looks.csv.gz')
 assert len(r)==1143*6*5 and not r.duplicated(['oid','day','rotation']).any()
 v=table(T/'priority8.csv')
 assert len(v)==8 and set(v.parent)==set(cases)
 u=pd.read_csv(T/'axis_scores.csv.gz',float_precision='round_trip')
 np.testing.assert_allclose(u.Ibc,u.CC*u.envelope,rtol=1e-10)
 np.testing.assert_allclose(u[['Ibc','Ia','II']].sum(1),1,atol=1e-8)
 for key,g in u.groupby(['history','model','calibration']):
  cv=g.query("role=='crossfit'")
  assert cv.oid.is_unique and set(cv.oid)==set(h.index[h.role=='crossfit'])
  assert cv.oid.map(h.fold).eq(cv.rotation).all()
  assert g[g.role!='crossfit'].groupby('oid').size().eq(5).all()
  for b in (32,56):
   col='cut'+str(b)
   assert g[col].nunique()==1
   assert (g['alert'+str(b)]==(g.usable&(g.Ibc>g[col]))).all()
   neg=g[g.role.eq('cut')&g.usable&g.oid.map(h.y).ne(2)]
   assert sum(neg['alert'+str(b)])<=len(neg)*b//1410
 perf=pd.read_csv(T/'performance.csv')
 e=perf[perf.rule.eq('equal_FPR')]
 assert e.FP.le(e.allowable).all()
 capped=perf.query("rule=='capped'")
 assert (capped.TP+capped.FP+capped.unknown_calls<=capped.eligible*capped.budget//1493).all()
 assert not pd.read_csv(T/'decisions.csv.gz').duplicated(['panel','history','model','rotation','budget','rule','oid']).any()
 shadow=pd.read_csv(T/'shadow.csv.gz')
 assert shadow.usable_p.between(0,1).all() and shadow.joint_p.le(shadow.usable_p+1e-10).all()
 assert shadow[['dIa','dII']].notna().all(axis=1).eq(shadow.received).all()
 tr=table(T/'registry_audit.csv')
 assert tr.index.equals(t.index)
 assert sum(tr.truth=='Ibc')==4 and tr.loc[tr.full90,'truth'].ne('Ibc').all()
 assert len(pd.read_csv(T/'historical_scores.csv.gz'))==1184*5
 for p in ['dev','external']:
  b=pd.read_csv(T/(p+'_pairs.csv'))
  assert not b.case.eq(b.control).any()
  for _,g in b.groupby(['panel','negative','positive','support']):assert g.case.is_unique and g.control.is_unique
  if p=='dev':assert b.case.map(h.fold).eq(b.control.map(h.fold)).all()
 print('Verified cohort seals, eight exclusions, grouped roles, five rotations, soft axes, matched pairs, rates, terminal decisions and shadow scoring.')
if __name__=='__main__':check()

"""Only dates, filters and measurement quality determine the contrasts."""
from common import *
def repeated(d):
 z=pairs(d)
 return len(z)>1 and z[-1][0]-z[0][0]>=3
def contrasts(d):
 t,b,f,s=d.T;elapsed=t-t[0];sn=f/s
 def change(k):
  return dict(dt=t[k]-t[0],band=b[k],snr=sn[k],index=k)
 # First opportunity at fixed day 7, before knowing whether another detection will arrive.
 end=np.searchsorted(elapsed,7,side='right')
 first=pairs(d[:end])
 used={v for p in first for v in p[1:]}
 if first and not repeated(d[:end]) and any(j not in used and t[j]>=first[0][0]+3 and elapsed[j]>=6 for j in range(end)):
  ret=end<len(d) and elapsed[end]<=30
  yes=ret and repeated(d[:end+1])
  yield 'offer',d[:end],d[:end+int(yes)],dict(returned=ret,completed=yes)
 # Restore early interior points, keeping the trigger, limits and the later history.
 ix=np.flatnonzero((elapsed>0)&(elapsed<=7))
 if len(ix) and elapsed[-1]>7:yield 'early',np.delete(d,ix,0),d,dict(added=len(ix))
 if not repeated(d):return
 k=next((j for j in range(3,len(d)) if repeated(d[:j+1])),None)
 assert k is not None
 yield 'prefix',d[:k],d[:k+1],change(k)
 if not repeated(np.delete(d,k,0)):yield 'terminal',np.delete(d,k,0),d,change(k)
 # Keep a common endpoint for the nested and matched sensitivity analyses.
 for e in range(k+1,len(d)):
  z=d[:e+1];no=np.delete(z,k,0)
  if repeated(no):break
  if e==k+1:yield 'anchor',no,z,change(k)
  choices=[]
  for j in range(1,e):
   if j==k or b[j]!=b[k] or abs(t[j]-t[k])>7 or not .5<=sn[j]/sn[k]<=2:continue
   v=np.delete(z,j,0)
   if repeated(v):choices.append((abs(t[j]-t[k]),j))
  if choices:
   gap,j=min(choices);v=np.delete(z,j,0)
   assert np.array_equal(no[[0,-1]],v[[0,-1]]) and sum(no[:,1])==sum(v[:,1])
   yield 'matched',no,v,dict(**change(k),gap=gap,snratio=sn[k]/sn[j])
   return
def measure():
 freeze()
 h,Y,sp,ids=data()
 _,full,lim,*_=joblib.load(N/'observed.joblib')
 m,curves=histories()
 assert m.trigger.min()>h.trigger.max()+90 and not m.index.intersection(h.index).size
 assert cKDTree(sky(h)).query(sky(m))[0].min()*206265>3
 assert not m.index.intersection(table(O/'validation_parents.csv').index).size
 save(m.reset_index(),'panel.csv')
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 views=[];audit=[]
 for j,o in enumerate([*ids,*m.index]):
  ext=o in curves
  d=curves[o] if ext else full[o]
  dust=m.at[o,'ebv'] if ext else h.at[o,'MWEBV']
  memo={}
  def add(v,kind,day=90):
   z=v.tobytes()
   if z not in memo:memo[z]=pack(o,v,dust,bank,[] if ext else lim[o])
   views.append(dict(kind=kind,phase='external' if ext else 'intervention',day=day,**memo[z]))
  if ext:
   for day in days:add(d[d[:,0]-d[0,0]<=day],'chron',day)
  for kind,a,b,extra in contrasts(d):
   assert np.array_equal(a[0],b[0]) and (kind=='matched' or len(a)<=len(b))
   add(a,kind+'_a');add(b,kind+'_b')
   audit.append(dict(oid=o,domain='test' if ext else 'dev',kind=kind,na=len(a),nb=len(b),end_a=a[-1,0],end_b=b[-1,0],**extra))
  if j%400==0:print('packed',j,len(views),flush=True)
 save(pd.DataFrame(audit),'contrasts.csv.gz')
 v=pd.DataFrame(views)
 joblib.dump(v,out/'views.joblib',compress=2)
 save(v[['oid','kind','day','n','ll0','ll1','ll2']],'templates.csv.gz')
def reconstruct():
 freeze()
 scratch=out/'work';scratch.mkdir(exist_ok=True)
 shutil.copyfile(O/'taxonomy.csv',scratch/'taxonomy.csv')
 f=joblib.load(O/'views.joblib')
 v=joblib.load(out/'views.joblib')
 joblib.dump(pd.concat([f,v],ignore_index=True),scratch/'views.joblib',compress=2)
 model.O=scratch;model.write=lambda *args:None
 q=model.fit()
 ref=old('scores.csv.gz');orig=q[q.kind.isin(ref.kind.unique())]
 assert list(orig.oid)==list(ref.oid)
 for k in ('fusion_Ibc','sub_Ibc','lr','static32','fusion_cut56'):
  np.testing.assert_allclose(orig[k],ref[k],atol=2e-6)
 save(q[~q.kind.isin(ref.kind.unique())],'measurements.csv.gz')
 print('verified original scores',len(orig),'new',len(q)-len(orig))
if __name__=='__main__':
 if 'score' not in sys.argv:measure()
 reconstruct()

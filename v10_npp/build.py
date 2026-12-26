"""Construction of prefix features and measured interventions. No outcomes in any feature."""
from registry import *
import joblib,sys
sys.path.insert(0,str(P))
from nplus_common import shape,EXT,evidence,data,roles,matrix,ratio_forest,class_rank,centered,calibrate,cutoff,at_budget
from observe import observe
from scipy.special import softmax,logsumexp
from taxonomy import labels,groups,family,subtype
cfg=json.loads((D/'protocol.json').read_text())
days=cfg['days']
def write(x,n):
 x.to_csv(O/n,index=False,float_format='%.14g',compression={'method':'gzip','mtime':0} if n.endswith('.gz') else None)
def raw(oid,ra,dec):
 b=json.load(gzip.open(S/'broker'/(oid+'.json.gz')))
 a=pd.DataFrame(b['detections'])
 if a.empty:return np.empty((0,4))
 sep=np.linalg.norm(sky(a)-sky(pd.DataFrame(dict(ra=[ra],dec=[dec]))),axis=1)*206265.
 a=a[(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&
      a.isdiffpos.isin([-1,1])&a.rb.ge(.55)&~a.dubious.eq(True)].sort_values('mjd').drop_duplicates(['pid','fid'])
 f=10**(.4*(27.5-a.magpsf))
 return np.c_[a.mjd,a.fid-1,a.isdiffpos*f,.4*np.log(10)*a.sigmapsf*f]
def pack(o,d,ebv,bank,lim=()):
 ll=evidence(bank,d,lim,ebv,d[0,0])[:3]
 v=d.copy();v[:,2:]/=10**(-.4*ebv*EXT[v[:,1].astype(int),None])
 return dict(oid=o,**shape(v),ll0=ll[0],ll1=ll[1],ll2=ll[2])
def pairs(d):
 t,b,f,e=d.T
 cand=[]
 for i in np.flatnonzero((b==0)&(f>=3*e)):
  for j in np.flatnonzero((b==1)&(f>=3*e)&(abs(t-t[i])<=1)):
   se=1.086*np.hypot(e[i]/f[i],e[j]/f[j])
   if se<=.25:cand.append((abs(t[i]-t[j]),i,j))
 used=set();ans=[]
 for _,i,j in sorted(cand):
  if i not in used and j not in used:
   ans.append(((t[i]+t[j])/2,i,j));used.update([i,j])
 return sorted(ans)
def more(b,d):
 if not len(b):return b
 duplicate=(abs(b[:,None,0]-d[None,:,0])<2/86400)&(b[:,None,1]==d[None,:,1])
 return b[~duplicate.any(1)]
def prepare():
 h,Y,sp,ids=data()
 _,full,lim,*_=joblib.load(N/'observed.joblib')
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 visits=pd.read_csv(P/'results/visits.csv.gz').query("arm=='F'").sort_values(['oid','day'])
 tab=joblib.load(P/'results/frames.joblib')
 a=tab.loc[visits.view].reset_index(drop=True)
 a['day']=visits.day.values;a['kind']='stream';a['phase']='development'
 assert np.array_equal(a.oid,visits.oid.values)
 dense=pd.read_csv(N/'features.csv').query("arm=='initial'").set_index('oid').loc[h.index[~sp]]
 ell=pd.read_csv(N/'likelihoods.csv').query("arm=='initial'").set_index('oid').loc[dense.index]
 dense[['ll0','ll1','ll2']]=ell[['ell_Ia','ell_II','ell_Ibc']].values
 dense['kind']='dense';dense['day']=90;dense['phase']='development'
 records=[];logs=[]
 def add(o,d,key):
  ll=lim[o] if d[0,0]==full[o][0,0] else []
  records.append(dict(kind=key,day=90,phase='intervention',**pack(o,d,h.at[o,'MWEBV'],bank,ll)))
 for o,row in table(P/'results/remaining45.csv').iterrows():
  # remaining45 starts with priority, so o is a priority string.
  track=o;o=row.oid;d=full[o];t=d[0,0]
  msg=dict(oid=o,parent=row.parent,track=track,n=len(d),prior_pairs=len(pairs(d)))
  if track in ('repeat paired g/r','constrain phase'):
   b=more(raw(o,h.at[o,'ra'],h.at[o,'dec']),d)
   b=b[(b[:,2]>=3*b[:,3])&(b[:,0]>=t-30)&(b[:,0]<=t+120)]
   before=b[b[:,0]<t];after=b[b[:,0]>t+90];inside=b[(b[:,0]>=t)&(b[:,0]<=t+90)]
   msg.update(earlier=len(before),extra90=len(inside),later=len(after))
   if track=='repeat paired g/r':
    v=np.vstack([d,inside]);v=v[v[:,0].argsort()]
    repeat=observe(v,np.zeros(3))['repeat']
    msg.update(repeated=repeat,after_pairs=len(pairs(v)))
    if len(inside):add(o,v,'archive90')
    if not repeat:
     # Look for an alternate pairing of measured epochs. No interpolated or manufactured flux.
     msg['beyond90_repeat']=observe(np.vstack([v,after]),np.zeros(3))['repeat']
   else:
    early=before[before[:,0]>=d[-1,0]-90]
    late=after[np.isin(after[:,1],d[:,1])]
    msg['same_band_late']=len(late)
    v=np.vstack([early,d,inside]);v=v[v[:,0].argsort()]
    if len(v)>len(d):add(o,v,'phase_archive')
    u=np.vstack([before,d,inside,late]);u=u[u[:,0].argsort()]
    ob=observe(u,np.zeros(3));msg.update(bracket_after=ob['bracket'],rise_after=ob['rise'],decline_after=ob['decline'])
  logs.append(msg)
 # Natural matched controls. Keep equal n, filter totals and endpoints. One view has a second pair, the other lacks it.
 for o in ids:
  d=full[o];pp=pairs(d)
  if len(pp)<2 or pp[-1][0]-pp[0][0]<3 or len(pp)>4:continue
  options=[]
  for k in range(1,len(d)-1):
   if not any(k in w[1:] for w in pp):continue
   v=np.delete(d,k,0)
   if observe(v,np.zeros(3))['repeat']:continue
   for j in np.flatnonzero((d[:,1]==d[k,1])&(abs(d[:,0]-d[k,0])<=7)):
    if j==0 or j==k or j==len(d)-1:continue
    u=np.delete(d,j,0)
    if not observe(u,np.zeros(3))['repeat']:continue
    if abs(np.log((d[k,2]/d[k,3])/max(.01,d[j,2]/d[j,3])))>np.log(2):continue
    options.append((abs(d[k,0]-d[j,0]),k,j))
  if options:
   _,k,j=min(options);add(o,np.delete(d,k,0),'no_repeat');add(o,np.delete(d,j,0),'with_repeat')
 write(pd.DataFrame(logs),'archive_search.csv')
 f=pd.concat([a,dense.rename_axis('oid').reset_index(),pd.DataFrame(records)],ignore_index=True)
 assert f.oid.isin(h.index).all()
 assert not f.n.isna().any()
 joblib.dump(f,O/'views.joblib',compress=2)
 print(f.kind.value_counts(),flush=True)
if __name__=='__main__':prepare()

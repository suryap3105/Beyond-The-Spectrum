from collect import W,cache,batches,download
import model,policy,shutil
from build import *
from scipy.special import logit,expit
from scipy.stats import binomtest
out=W/'results';out.mkdir(exist_ok=True)
BUD=(32,56)
def save(q,file):
 q.to_csv(out/file,index=False,float_format='%.15g',compression={'method':'gzip','mtime':0} if file.endswith('.gz') else None)
def read(file):return pd.read_csv(out/file,low_memory=False)
def old(file):return pd.read_csv(O/file,low_memory=False)
def score(q,key='sub'):
 return np.log(q[[key+'_Ia',key+'_II']].rdiv(q[key+'_Ibc'],axis=0).to_numpy())
def decision(z):return -np.logaddexp(-z[...,0],-z[...,1])
def votes(w,l):return binomtest(w,w+l).pvalue if w+l else 1.
def interval(w,n):
 if n==0:return np.nan,np.nan
 lo,hi=binomtest(int(w),int(n)).proportion_ci(method='wilson')
 return lo,hi
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
 files=[W/p for p in ['collect.py','common.py','design.md','measure.py','sources/pool.csv','sources/veto.csv']]
 files+=[D/p for p in ['protocol.json','model.py','policy.py','build.py','taxonomy.py','registry.py','results/taxonomy.csv','results/scores.csv.gz','results/decisions.csv','results/sequential_cuts.csv','results/views.joblib','results/residual45.csv']]
 files+=[N/'observed.joblib',N/'bank.npz',N/'hosts.csv',N/'features.csv',N/'likelihoods.csv',N.parent/'physical.py',N.parent/'inference.py',P/'observe.py']
 files+=sorted(cache.glob('*.csv.gz'))
 version={str(p.relative_to(R)):sha(p) for p in files}
 path=W/'freeze.json'
 if path.exists():assert version==json.loads(path.read_text()),'Frozen input changed'
 else:path.write_text(json.dumps(version,indent=2))
def histories():
 panel=table(cache/'pool.csv')
 assert len(list(cache.glob('*.csv.gz')))==len(batches())
 a=pd.concat([download(i) for i in batches()],ignore_index=True)
 sep=np.linalg.norm(sky(a)-sky(panel.loc[a.oid]),axis=1)*206265.
 a=a[(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&
      a.isdiffpos.eq(1)&a.rb.ge(.55)&~a.dubious.eq(True)].sort_values(['mjd','pid']).drop_duplicates(['oid','pid','fid'])
 f=10**(.4*(27.5-a.magpsf));a['F']=f;a['sigma']=f*.4*np.log(10)*a.sigmapsf
 groups={o:np.c_[g.mjd,g.fid-1,g.F,g.sigma] for o,g in a[a.F>=3*a.sigma].groupby('oid')}
 curves={};reasons=[]
 for o,v in panel.iterrows():
  cl=subtype(v.type)
  if cl not in family:reason='taxonomy'
  elif o not in groups:reason='no trigger'
  elif not (60676<=groups[o][0,0]<61041 and abs(groups[o][0,0]-v.discovery)<=60):reason='outside trigger window'
  else:
   d=groups[o];curves[o]=d[d[:,0]-d[0,0]<=90]
   reason='included'
  reasons.append(reason)
 panel['reason']=reasons;save(panel.reset_index(),'screen.csv')
 m=panel.loc[list(curves)].copy()
 m['trigger']=[d[0,0] for d in curves.values()];m['n']=[len(d) for d in curves.values()]
 m['branch']=m.type.map(subtype);m['truth']=m.branch.map(lambda k:['Ia','II','Ibc'][family[k]])
 m['classification_receipt_mjd']=np.nan
 return m,curves

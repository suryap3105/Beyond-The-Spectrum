from pathlib import Path
import sys,os,json,hashlib,gzip,io
W=Path(__file__).resolve().parent
R=W.parent
sys.path.insert(0,str(R/'v10_n4'))
from lib4 import R,N,P,Q,PP,T,table,sha,tax,cases,metrics,rankcall,np,pd,joblib,expit,logit,cKDTree
O=W/'results'; S=W/'sources'
for p in [O,S]:p.mkdir(exist_ok=True)
def write(d,name):
 if not isinstance(d,pd.DataFrame):d=pd.DataFrame(d)
 d.to_csv(O/name,index=False,float_format='%.15g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
def seal(name,files):
 a={p.relative_to(R).as_posix():sha(p) for p in sorted(set(files))}
 f=W/(name+'.json')
 if f.exists():
  old=json.loads(f.read_text());assert a==old,[k for k in set(old)|set(a) if a.get(k)!=old.get(k)]
 else:f.write_text(json.dumps(a,indent=2))
 print(name,len(a),flush=True)
def initial():
 files=[W/'design.md',P/'ledger.csv',T/'roles.csv',T/'roster.csv',T/'trajectories.csv.gz',PP/'results/taxonomy.csv',Q/'panel.csv',Q/'sensitivity/panel.csv',Q/'curator_key.csv',R/'v101s/results/joint_parents.csv',R/'v101_102j/frozen.npz',R/'v101_102j/visits.csv',R/'v101_102j/views.joblib',N/'observed.joblib',R/'v10/inputs/identity_records.csv.gz']
 for d in R.glob('v10*'):
  if d==W:continue
  for t in [d,d/'results']:
   for k in ['record.json','*exclusion*.gz','*roster*.csv','*parents.csv','*seal*.json','*freeze*.json','*protocol*.json']:files.extend(t.glob(k))
 seal('baseline',files)
if __name__=='__main__':initial()

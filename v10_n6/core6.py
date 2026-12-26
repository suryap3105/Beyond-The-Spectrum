from pathlib import Path
import os,sys,hashlib,json,gzip,io
W=Path(__file__).resolve().parent; R=W.parent
sys.path.insert(0,str(R/'v10_n4'))
from lib4 import table,sha,np,pd,joblib,P,Q,T,N,PP,metrics,rankcall,expit,logit,cKDTree
D=R/'v10_n5';V=D/'results';S=W/'sources';S.mkdir(exist_ok=True)
O=Path(os.environ.get('N6_OUTPUT',W/'results')).resolve()
assert O.is_relative_to(W) and O!=W
O.mkdir(exist_ok=True,parents=True)
def save(x,name):
 if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
 path=O/name
 if path.exists():raise FileExistsError(path)
 x.to_csv(path,index=False,float_format='%.15g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
def lock(name,files):
 d={p.relative_to(R).as_posix():sha(p) for p in sorted(set(files))}
 p=O/(name+'.json')
 if p.exists():assert d==json.loads(p.read_text()),name
 else:
  with p.open('x') as f:json.dump(d,f,indent=2)
 print(name,len(d),flush=True)
def freeze():
 names=[D/'baseline.json',D/'record.json',D/'development.json',D/'parents.json']
 paths=[R/k for p in names for k in json.loads(p.read_text()).get('files',json.loads(p.read_text()))]
 lock('baseline',names+paths+[W/'design.md',P/'host_context.csv',P/'ledger.csv',T/'trajectories.csv.gz',V/'error_details.csv',*R.glob('v10*/record.json')])
def base():
 d=table(V/'error_details.csv');roles=table(V/'roles.csv')
 assert d.index.is_unique and len(d)==869 and d.parent.is_unique and (d.outcome=='FN').sum()==34
 assert not roles.loc[d.index,['close','shared_host']].any().any()
 assert not table(P/'host_context.csv').loc[d.index].galaxy.dropna().duplicated().any()
 return d
def qlog(p):return logit(np.clip(p,.001,.999))
BUD=(32,56)
def counts(y,call,old):
 from scipy.stats import binomtest,beta
 y=np.asarray(y,bool);m=metrics(y,call);g=int(sum(y&call&~old));l=int(sum(y&~call&old))
 return dict(**m,gain=g,lost=l,net=g-l,fp_added=sum(~y&call&~old),fp_removed=sum(~y&~call&old),deltaFP=sum(~y&call)-sum(~y&old),paired_p=binomtest(g,g+l).pvalue if g+l else 1.,upper95=beta.ppf(.95,m['FP']+1,m['negative']-m['FP']) if m['negative']>m['FP'] else 1.)
if __name__=='__main__':freeze();base()

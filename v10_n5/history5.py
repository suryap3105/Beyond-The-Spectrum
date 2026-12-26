"""Extract the historical terminal features without reading any outcomes in the recovery fit."""
from base5 import *
from axes4 import sky4
def raw():
 m=table(Q/'sensitivity/panel.csv')
 src=R/'v10_nppp/sources'
 a=pd.concat([pd.read_csv(p,dtype={'pid':str}) for p in sorted(src.rglob('*.csv.gz'))],ignore_index=True)
 a=a[a.oid.isin(m.index)].copy()
 sep=np.linalg.norm(sky4(a)-sky4(m.loc[a.oid]),axis=1)*206265
 a=a[(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&
      a.isdiffpos.eq(1)&a.rb.ge(.55)&~a.dubious.eq(True)].sort_values(['mjd','pid']).drop_duplicates(['oid','pid','fid'])
 flux=10**(.4*(27.5-a.magpsf));a['F']=flux;a['sigma']=flux*.4*np.log(10)*a.sigmapsf
 curves={}
 for o,v in a[a.F>=3*a.sigma].groupby('oid'):
  d=np.c_[v.mjd,v.fid-1,v.F,v.sigma];d=d[d[:,0]-d[0,0]<=90]
  assert len(d)==m.at[o,'n'] and abs(d[0,0]-m.at[o,'trigger'])<1e-6 and d[:,0].max()<61375
  curves[o]=d
 assert len(curves)==len(m)
 return curves,m
def run():
 sys.path.insert(0,str(R/'v101_102j'))
 from base_j import G,F,TH,MAIN,B
 curves,m=raw();ids=[];X=[]
 for o,d in curves.items():
  sel=TH.choose(np.c_[d,np.zeros(len(d))],np.full(len(d),30.),MAIN)[0]
  b=d[sel]
  if B.usable(b):
   X.append(G.vec(b,np.empty((0,3)),m.at[o,'ebv'])[0]);ids.append(o)
 X=np.array(X);rows=[]
 for k in range(5):
  pred,_=F.frozen(X,k)
  q=pd.DataFrame(pred(X),index=ids,columns=['Ia','II','Ibc']).reindex(m.index)
  q['rotation']=k;q['oid']=q.index;rows.append(q)
  print(k,len(q),flush=True)
 write(pd.concat(rows),'historical_H.csv.gz')
if __name__=='__main__':run()

"""Out-of-sample replay of published H on the new direct-opportunity frame."""
from lib4 import *
sys.path.insert(0,str(R/'v101_102j'))
from base_j import G,F,TH,MAIN,B
def main():
 lock_data()
 m,curves=cohort()
 a=np.load(R/'v101_102j/frozen.npz')
 v=pd.read_csv(R/'v101_102j/visits.csv').query("arm=='H'").set_index('oid').loc[a['ids']]
 original=table(P/'ledger.csv').loc[v.index]
 h=table(R/'v101s/results/joint_parents.csv').loc[v.index]
 visits=[];rows=[];xx=[];ids=[]
 for o,d in curves.items():
  sel=TH.choose(np.c_[d,np.zeros(len(d))],np.full(len(d),30.),MAIN)[0]
  b=d[sel];ok=B.usable(b)
  for j in sel:visits.append(dict(oid=o,step=int(j)))
  if not ok:continue
  x=G.vec(b,np.empty((0,3)),m.at[o,'ebv'])[0]
  xx.append(x);ids.append(o)
 save(pd.DataFrame(visits),'H_visits.csv')
 X=np.array(xx)
 for k in range(5):
  vi=v.loc[(v.idx>=0)&(h.fold==k)]
  p=a['p'+str(k)][vi.idx]
  np.testing.assert_allclose(p[:,2],original.loc[vi.index,'H_p_Ibc'],atol=1e-7)
  cut=float(a['cut'+str(k)])
  pred,_=F.frozen(X,k)
  q=pd.DataFrame(pred(X),index=ids,columns=['Ia','II','Ibc']).reindex(m.index)
  q['supported']=q.Ibc.notna();q['rotation']=k;q['oid']=q.index;q['H_cut']=cut;q['H_alert']=q.Ibc.ge(cut)
  rows.append(q)
  print(k,cut,q.H_alert.sum(),flush=True)
 save(pd.concat(rows),'H_external.csv.gz')
if __name__=='__main__':main()

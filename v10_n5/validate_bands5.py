"""Fixed response-function sensitivity experiment. Previous ZTF/PS1 physical library only."""
from base5 import *
from observability5 import stats
sys.path.insert(0,str(R/'v10_n'))
from physical import evidence
def run():
 z=table(O/'yse.csv');q=pd.read_csv(O/'yse_phot.csv.gz')
 eligible=set(pd.read_csv(O/'yse_template_scores.csv').parent)
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 rows=[]
 for o,g in q.groupby('parent'):
  if o not in eligible:continue
  r=z.loc[o];u=g[g.mjd.between(r.trigger-1.e-6,r.trigger+90)].drop_duplicates().sort_values('mjd')
  for arm in ['XY','XYi','XYgr','XYgri','XYgriz']:
   d=u[u.band.isin(list(arm))]
   a=np.c_[d.mjd,d.band.map('XYgriz'.index),d.flux,d.sigma]
   e=evidence(bank,a,[],r.ebv,r.trigger)[:3]
   rows.append(dict(parent=o,arm=arm,CC=np.logaddexp(e[1],e[2])-e[0],envelope=e[2]-e[1],Ibc=e[2]-np.logaddexp(e[0],e[1])))
 out=pd.DataFrame(rows);write(out,'response_scores.csv')
 out['truth']=out.parent.map(z.truth);items=[]
 for arm,g in out.groupby('arm'):
  for task in ['CC','envelope','Ibc']:
   v=g[g.truth!='Ia'] if task=='envelope' else g
   items.append(dict(bands=arm,task=task,**stats(v.truth!='Ia' if task=='CC' else v.truth=='Ibc',v[task])))
 write(items,'response_ablation.csv')
 print(pd.DataFrame(items)[['bands','task','AUC','AP','TP32','TP56']].round(3).to_string(index=False))
if __name__=='__main__':run()

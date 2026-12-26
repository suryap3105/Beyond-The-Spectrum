"""Reproduce N5 evidence and decompose score movement under frozen feature substitutions."""
from core6 import *
sys.path.insert(0,str(D))
from observability5 import common,color,model
from scipy.stats import rankdata
def run():
 a=base();r=table(V/'roles.csv');tr=r[r.quality&r.role.eq('crossfit')]
 z=pd.read_csv(T/'trajectories.csv.gz')
 d=z[z.arm=='full'].set_index('oid');e=z[z.arm=='H'].set_index('oid').loc[a.index].reindex(columns=common)
 train=d.loc[tr.index];idx=np.flatnonzero((train.nights>=2)&(train.sn3>=2))
 u=d.loc[a.index].reindex(columns=common)
 coverage='n sn3 nights span snr frac_g g_n r_n g_span r_span'.split()
 shape=[k for k in common if k not in color+coverage]
 fam=[color,coverage,shape]
 inputs=[train.reindex(columns=common)]
 for mask in range(8):
  w=e.copy()
  for j,keys in enumerate(fam):
   if mask&(1<<j):w[keys]=u[keys]
  inputs.append(w)
 X=pd.concat(inputs);yy=np.r_[tr.y.values,np.full(len(X)-len(tr),-1)]
 evidence=[]
 for seed in range(20):
  rng=np.random.default_rng(82733+seed)
  p=model(X,yy,rng.choice(idx,len(idx)),np.arange(len(tr),len(X)),seed=139+seed,trees=80)
  evidence.append(logit(np.clip(p[:,2],.0001,.9999)).reshape(8,-1))
 out=np.mean(evidence,0)
 np.testing.assert_allclose(out[-1],a.evidence,atol=1.e-7)
 result=pd.DataFrame(dict(oid=a.index,parent=a.parent,truth=a.truth,branch=a.branch,sparse_on_full_model=out[0],complete=out[7],H=a.H))
 for j,k in enumerate(['colour','coverage','morphology']):
  v=1<<j
  result[k]=sum((out[mask|v]-out[mask])*(1/6 if mask.bit_count()==1 else 1/3) for mask in range(8) if not mask&v)
 np.testing.assert_allclose(result[['colour','coverage','morphology']].sum(1),out[7]-out[0],atol=1e-8)
 result['same_schedule_model']=out[0]-a.H.values
 result['equal_logit_shift']=(out[7]-a.H.values)*.5
 result['shift_largest']=result[['colour','coverage','morphology','same_schedule_model']].abs().idxmax(axis=1)
 save(result,'explanations.csv')
 q=table(O/'fusion_transition_audit.csv')
 print(result.loc[(q.truth=='Ibc')&q.transition56.isin(['H only','fusion only']),['parent','colour','coverage','morphology','same_schedule_model']].round(3).to_string(index=False))
if __name__=='__main__':run()

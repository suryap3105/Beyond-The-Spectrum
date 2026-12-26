from base5 import *
from scipy.stats import binomtest
def report():
 r=table(O/'roles.csv');x=table(O/'residual_predictions.csv')
 w=x[x.role.eq('crossfit')].join(r[['truth','parent','branch','fold']])
 obs=pd.read_csv(O/'envelope_features.csv')
 y=w.truth.eq('Ibc').values
 sel=rankcall(w.conditional.values,y,32)
 w['alert']=sel
 w['outcome']=np.select([sel&y,sel&~y,~sel&y],['TP','FP','FN'],'TN')
 w['evidence_state']=np.select([w.H_p.isna(),w.CC<.5,w.env<.5],['H abstain','weak CC','weak conditional envelope'],'both >= .5')
 w['negative_rank']=np.array([sum(w.conditional[~y]>=v) for v in w.conditional])
 w=w.join(obs[obs.arm=='full'].set_index('oid')[['n','span','plateau','cooling_x','r_dm15','color','err','snr','peak_sd']])
 w['measured_colour']=w.color.notna()
 write(w.reset_index(),'error_details.csv')
 summary=w.groupby(['outcome','evidence_state']).agg(n_events=('n','size'),n_median=('n','median'),days=('span','median'),snr=('snr','median'),with_colour=('measured_colour','sum'),plateau_known=('plateau',lambda x:(x!='unobserved').sum())).reset_index()
 write(summary,'errors.csv')
 print(summary.to_string(index=False))
 # Sensitivity to correlated host and outer partitions, without local re-tuning.
 rows=[]
 for b in [32,56]:
  before=rankcall(w.H.values,y,b)
  for method in ['conditional','equal']:
   after=rankcall(w[method].values,y,b)
   for k in range(5):
    i=w.fold.eq(k).values
    rows.append(dict(fold=k,method=method,budget=b,n=sum(i),Ibc=sum(i&y),TP=sum(i&y&after),FP=sum(i&~y&after),new=sum(i&y&after&~before),lost=sum(i&y&~after&before)))
 write(rows,'fold_diagnostics.csv')
 # Later roster has 55 non-benchmark classifications. Keep them separate from unresolved returns.
 m=table(T/'outcomes.csv')
 m.loc[m.truth.eq('unresolved')&m.source_type.ne('-'),'truth']='outside'
 u=m.join(x[['H32','H56','conditional32','conditional56','equal32','equal56']])
 write(u.groupby(['truth','full90']).agg(n=('parent','size'),**{k:(k,'sum') for k in ['H32','H56','conditional32','conditional56','equal32','equal56']}).reset_index(),'censoring.csv')
 f=pd.read_csv(O/'bootstrap_scores.csv.gz')
 assert f.env.min()>=-1e-12 and f.env.max()<=1+1e-12
 print('Envelope range',f.env.min(),f.env.max())
 # All available intervals condition on fixed predictions. No trial selection.
 vals=[]
 for arm in ['H','full']:
  t=obs[obs.arm==arm].set_index('oid').loc[w.index]
  for k in ['Ibc','II','Ia']:
   a=t.loc[w.truth==k]
   vals.append(dict(arm=arm,truth=k,events=len(a),known_plateau=sum(a.plateau!='unobserved'),known_shoulder=sum(a.shoulder!='unobserved'),known_cooling=sum(a.cooling_x!='unobserved'),colour=a.color.notna().sum(),dm15=a.r_dm15.notna().sum()))
 write(vals,'feature_coverage.csv')
 # Scalar calibration summaries. No outcome used to choose a threshold.
 a=pd.read_csv(O/'calibration_diagnostics.csv')
 a['weighted_error']=a.n*(a['mean']-a.observed).abs()
 s=a.groupby(['panel','method']).agg(n=('n','sum'),pos=('Ibc','sum'),brier=('Brier','first'),ratio=('ratio','first'),ece=('weighted_error','sum'))
 s.ece/=s.n
 write(s.reset_index(),'calibration_summary.csv')
 if len(pd.read_csv(O/'shadow_observations.csv'))!=11430:raise AssertionError()
if __name__=='__main__':report()

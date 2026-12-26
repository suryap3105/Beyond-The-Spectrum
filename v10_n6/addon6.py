"""Post-comparison sensitivity only. The native-floor arm was scored in evaluate6.
Hold every existing alert and test the same zero-cut-negative screen on other baselines.
"""
from core6 import *
def run():
 m=table(O/'calibrated.csv.gz');c=pd.read_csv(O/'cutoffs.csv')
 methods=c[c.seed==-1].set_index('method')
 dev=base();later=table(T/'outcomes.csv')
 panels={'OOF':dev,'chronological':table(Q/'panel.csv'),'enriched':table(Q/'sensitivity/panel.csv'),'later':later[later.truth.isin(['Ia','II','Ibc'])]}
 s=pd.read_csv(O/'scores.csv.gz')
 k='half_rank_fusion';byseed=c.query("method==@k and seed!=-1").set_index('seed')
 s=s.join(byseed,on='seed',rsuffix='_r')
 crosses=expit(s.intercept+s.slope*s[k])>s.zero
 freq=crosses.groupby(s.oid).sum()
 extra=[];rows=[];detail=[]
 for panel,q in panels.items():
  cur=m.loc[q.index];y=q.truth.eq('Ibc').values
  hist={'fixed'+str(b):cur['H'+str(b)].values for b in BUD}
  if panel=='OOF':hist['native']=dev.H_native.astype(str).eq('True').values
  for b in BUD:hist['rank'+str(b)]=rankcall(cur.H.values,y,b)
  for key,ref in hist.items():
   for model,r in methods.iterrows():
    val=cur['p_'+model].values
    floor=val>r.zero;decision=floor|ref
    rows.append(dict(panel=panel,reference=key,model=model,**counts(y,decision,ref)))
    if model==k:
     for o in q.index[floor]:
      detail.append(dict(panel=panel,reference=key,oid=o,parent=q.at[o,'parent'],branch=q.at[o,'branch'],added=not ref[q.index.get_loc(o)],votes=freq[o],cut_p=r.zero,score=cur.at[o,'p_'+k]))
   # Stability of the add-on itself conditional on the same H reference
   u=pd.DataFrame(dict(oid=s.oid,seed=s.seed,crosses=crosses)).pivot(index='oid',columns='seed',values='crosses').loc[q.index]
   for seed in u:
    extra.append(dict(panel=panel,reference=key,seed=seed,**counts(y,u[seed].values|ref,ref)))
 save(rows,'held_alerts.csv');save(detail,'screen_crossings.csv');save(extra,'screen_repeats.csv')
 u=pd.DataFrame(rows);g=pd.DataFrame(extra);t=pd.DataFrame(detail)
 print(u.query("model==@k")[['panel','reference','TP','FP','gain','fp_added']].to_string(index=False))
 print(t.query("reference=='native' or (added and reference=='fixed32')").to_string(index=False))
 print(g.query("reference=='native'")[['gain','fp_added']].value_counts())
if __name__=='__main__':run()

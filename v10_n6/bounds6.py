"""Necessary conditions for a monotone decision surface, never a fitted selector."""
from core6 import *
def run():
 a=table(O/'fusion_transition_audit.csv');f=table(O/'case_review.csv')
 y=a.truth.eq('Ibc').values;neg=a[~y];other=neg[['H','CC','env']].values
 out=[];ids=[];blocks=[]
 for budget in BUD:
  keep=rankcall(a.H.values,y,budget)
  protected=a.loc[y&keep,['H','CC','env']].values
  mandatory=(other[:,None,:]>=protected).all(2).any(1)
  cap=int(sum(~y)*budget//1410)
  for o,r in f.iterrows():
   box=other>=a.loc[o,['H','CC','env']].values.astype(float)
   both=box[:,1:].all(1);all3=box.all(1)
   assert sum(both)==r.above_CC_env
   blocks.append(dict(oid=o,parent=r.parent,weak=r.evidence_state=='weak CC',budget=budget,cap=cap,H_hit=keep[a.index.get_loc(o)],CC_env=both.sum(),H_CC_env=all3.sum(),required_H_TPs=mandatory.sum(),union=(mandatory|all3).sum(),feasible=(mandatory|all3).sum()<=cap,extra_if_all_held=sum(all3&~keep[~y]),Ia=sum(all3&neg.truth.eq('Ia')),II=sum(all3&neg.truth.eq('II'))))
   if budget==32:
    for j in np.flatnonzero(all3):
     z=neg.iloc[j]
     ids.append(dict(oid=o,parent=r.parent,control=neg.index[j],control_name=z.parent,branch=z.branch,H=z.H,CC=z.CC,env=z.env,original_FP=keep[~y][j]))
 v=pd.DataFrame(blocks);save(v,'monotone_bounds.csv');save(ids,'dominant_negatives.csv.gz')
 # All high-cut methods, no selecting thresholds from misses.
 sc=table(O/'calibrated.csv.gz');cut=pd.read_csv(O/'cutoffs.csv')
 frames={'OOF':a,'chronological':table(Q/'panel.csv'),'enriched':table(Q/'sensitivity/panel.csv'),'later':table(T/'outcomes.csv')}
 for k,d in frames.items():
  t=sc.loc[d.index]
  for r in cut[cut.seed==-1].itertuples():
   calls=t['p_'+r.method].gt(r.zero)
   for o in t.index[calls]:
    out.append(dict(panel=k,method=r.method,oid=o,parent=d.at[o,'parent'],truth=d.at[o,'truth'],branch=d.at[o,'branch'],original_miss=o in f.index,weak=(o in f.index and f.at[o,'evidence_state']=='weak CC'),H_rank32=a.at[o,'H_gap32']>0 if k=='OOF' else None,H_rank56=a.at[o,'H_gap56']>0 if k=='OOF' else None))
 w=pd.DataFrame(out);save(w,'all_screen_crossings.csv')
 print(v.query("budget==32 and weak")[['parent','CC_env','H_CC_env','union','extra_if_all_held']].to_string(index=False))
 print(v[v.weak].groupby('budget').feasible.sum())
 print(w[w.method.isin(['balanced','half_rank_fusion','nested','guard'])].to_string(index=False))
if __name__=='__main__':run()

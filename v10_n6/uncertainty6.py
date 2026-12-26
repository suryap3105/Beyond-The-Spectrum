from core6 import *
def run():
 a=base();s=pd.read_csv(O/'scores.csv.gz')
 seeds=sorted(s.seed.unique());m=s.set_index(['seed','oid']).loc[pd.MultiIndex.from_product([seeds,a.index])]
 y=a.truth.eq('Ibc').values;pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
 names=['H','CC','envelope','rank_fusion','nested','guard','half_balanced']
 mat=np.stack([m[k].values.reshape(len(seeds),-1) for k in names],2)
 rng=np.random.default_rng(666902)
 rows=[]
 for i in range(2000):
  ix=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
  score=mat[rng.integers(0,len(seeds),len(seeds))].mean(axis=0)[ix]
  n=len(pos);ordered=np.sort(score[n:],axis=0)[::-1]
  for b in BUD:
   selected=score>ordered[len(neg)*b//1410]
   gains=(selected&~selected[:,0:1])[:n].sum(axis=0)
   lost=(~selected&selected[:,0:1])[:n].sum(axis=0)
   f=selected[n:].sum(axis=0)
   for j in range(1,len(names)):rows.append((i,names[j],b,gains[j],lost[j],gains[j]-lost[j],f[j]-f[0]))
 t=pd.DataFrame(rows,columns='draw method budget gained lost change dFP'.split())
 save(t,'residual_bootstrap.csv.gz')
 out=[]
 for (k,b),g in t.groupby(['method','budget']):
  out.append(dict(method=k,budget=b,lower=g.change.quantile(.025),upper=g.change.quantile(.975),gain_fraction=(g.change>0).mean(),strict_fraction=((g.change>0)&(g.lost==0)&(g.dFP<=0)).mean()))
 save(out,'residual_intervals.csv')
 # Repetition-level subtype composition including displacements, on the same 824 negatives.
 rr=m.loc[:,names].values.reshape(len(seeds),len(y),-1)
 subs=[]
 for b in BUD:
  calls=rr>np.sort(rr[:,~y],axis=1)[:,::-1][:,[sum(~y)*b//1410]]
  for branch in a.branch.unique():
   mask=a.branch.eq(branch).values
   for j,name in enumerate(names):
    pop=calls[:,mask,j];basecall=calls[:,mask,0]
    for i,seed in enumerate(seeds):
     subs.append((b,seed,name,branch,a.truth[mask].iloc[0],mask.sum(),pop[i].sum(),(pop[i]&~basecall[i]).sum(),(~pop[i]&basecall[i]).sum()))
 save(pd.DataFrame(subs,columns='budget seed method branch truth parents selected added lost'.split()),'repeat_composition.csv')
 print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':run()

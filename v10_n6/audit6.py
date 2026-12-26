"""Immutable N5 terminal comparisons, never imported by the recovery learner."""
from core6 import *
from scipy.stats import rankdata
from itertools import combinations
def audit():
 a=base();ids=a.index
 y=a.truth.eq('Ibc').values;M=len(a)
 f=pd.read_csv(V/'bootstrap_scores.csv.gz');f=f[f.oid.isin(ids)].set_index(['seed','oid']).loc[pd.MultiIndex.from_product([range(20),ids])]
 def mat(k):return f[k].values.reshape(20,M)
 j=table(P/'ledger.csv').loc[ids];host=table(P/'host_context.csv').loc[ids]
 e=pd.read_csv(V/'envelope_features.csv').query("arm=='full'").set_index('oid').loc[ids]
 a['colour_count']=e.pairs;a['peak_inside']=e.inside;a['rise']=e.r_rise;a['fade']=e.r_fade
 a['peak_mag']=e.peak;a['ebv']=e.ebv;a['host_active']=host.active;a['portable']=host.portable
 a['site_gr']=host.site_gr;a['z_diagnostic']=j.z;a['z_catalogue']=j.reference_z;a['measured_bands']=(e.g_n.gt(0).astype(int)+e.r_n.gt(0))
 a['evidence_shift']=a.equal-a.H
 assert np.allclose((a.H+a.evidence)/2,a.equal,atol=1e-6)
 for method in ['H','equal','conditional','evidence']:
  a[method+'_rank']=rankdata(-a[method]);a[method+'_rank_sd']=rankdata(-mat(method),axis=1).std(0)
 a['percentile_gain']=100*(a.H_rank-a.equal_rank)/M
 a['H_CC']=1-j.H_p_Ia;a['H_env']=j.H_p_Ibc/a.H_CC.clip(lower=.00001)
 a['delta_CC']=a.CC-a.H_CC;a['delta_env']=a.env-a.H_env
 a['observed_colour']=e.color.notna()
 tables=[];parts=[];swaps=[]
 for b in BUD:
  h=rankcall(a.H.values,y,b);v=rankcall(a.equal.values,y,b);cur=rankcall(a.conditional.values,y,b)
  assert h[y].sum()==(12 if b==32 else 13) and v[y].sum()==(9 if b==32 else 17)
  if b==32:assert np.array_equal(cur,a.alert)
  label=np.select([h&v,h,v],['shared','H only','fusion only'],'neither')
  a['transition'+str(b)]=label
  for m in ['H','equal','conditional','evidence']:
   s=a[m].values;lim=np.sort(s[~y])[::-1][sum(~y)*b//1410]
   a[m+'_gap'+str(b)]=s-lim
   a[m+'_runs'+str(b)]=np.stack([rankcall(x,y,b) for x in mat(m)]).sum(0)
   a[m+'_fixed_runs'+str(b)]=mat(m+str(b)).sum(0)
  for flag in ['shared','H only','fusion only','neither']:
   for fam in ['Ibc','negative']:
    g=a[(label==flag)&(y if fam=='Ibc' else ~y)]
    tables.append(dict(budget=b,transition=flag,family=fam,parents=len(g),**g[['CC','env','n','span','snr','peak_mag','z_diagnostic','colour_count','observed_colour','peak_inside','H_p','evidence_shift','host_active']].median().to_dict()))
  u=a.assign(transition=label,budget=b)
  u['subgroup']=np.where(u.truth.eq('II')&~u.branch.eq('IIb'),'other II',u.branch)
  parts.append(u.groupby(['budget','transition','truth','subgroup']).size().reset_index(name='n'))
  swaps.append(u[h!=v].reset_index())
 save(a.reset_index(),'fusion_transition_audit.csv');save(pd.concat(swaps),'fusion_gain_loss.csv');save(pd.concat(parts),'fusion_subtype_analysis.csv');save(tables,'transition_summary.csv')
 weak=a[a.outcome.eq('FN')].copy();assert sum(weak.evidence_state=='weak CC')==24
 weak['H_reclaimed']=weak.H_gap32>0
 weak['missing_signal']=np.select([~weak.observed_colour,weak.n<8,weak.span<15,weak.r_dm15.isna()],['no measured colour','fewer than eight','short span','no r decline at 15d'],'decline available')
 weak['false_alerts_ahead_H']=[sum(a.loc[~y,'H']>=s) for s in weak.H]
 weak['false_alerts_ahead_equal']=[sum(a.loc[~y,'equal']>=s) for s in weak.equal]
 weak['FP_majority']=[a.loc[(~y)&(a.conditional>=s),'truth'].mode().iloc[0] for s in weak.conditional]
 save(weak.sort_values('negative_rank').reset_index(),'miss34.csv')
 save(a[(~y)&((a.H_rank<=60)|(a.equal_rank<=60)|(a.conditional_rank<=60))].reset_index(),'tail_controls.csv')
 print(pd.crosstab(weak.evidence_state,weak.branch))
 print(weak[weak.evidence_state=='weak CC'][['parent','H_p','CC','env','n','span','colour_count','negative_rank']].sort_values('negative_rank').round(2).to_string(index=False))
 # Paired sampling conditional on class counts. Exactly one retained object per known host.
 rng=np.random.default_rng(7341);pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
 rows=[];x=a.H.values;z=a.equal.values;rep=mat('equal')
 cuts=table(V/'frozen_cuts.csv')
 def limit(m,b):
  w=cuts.loc[m];return (logit(w['cut'+str(b)])-w.intercept)/w.slope
 for t in range(2000):
  ix=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
  mix=rep[rng.integers(0,20,20)].mean(0)
  for mode,u,r in [('parent',ix,z),('training',np.arange(M),mix),('joint',ix,mix),('single_run',ix,rep[t%20])]:
   yy=y[u];hh=x[u];rr=r[u]
   for b in BUD:
    for rule in ('equal_FP','fixed'):
     if rule=='equal_FP':c=rankcall(hh,yy,b);d=rankcall(rr,yy,b)
     else:c=hh>limit('H',b);d=rr>limit('equal',b)
     rows.append((t,mode,b,rule,np.sum(yy&d)-np.sum(yy&c),np.sum(~yy&d)-np.sum(~yy&c),np.sum(yy&c&~d)))
 z=pd.DataFrame(rows,columns=['draw','resample','budget','rule','deltaTP','deltaFP','lost'])
 save(z,'fusion_repeat_bootstrap.csv')
 result=[]
 for k,g in z.groupby(['resample','budget','rule']):
  result.append(dict(resample=k[0],budget=k[1],rule=k[2],**{v+tag:g[v].quantile(p) for v in ['deltaTP','deltaFP'] for tag,p in [('low',.025),('mid',.5),('high',.975)]},gain_rate=(g.deltaTP>0).mean(),strict=((g.deltaTP>0)&(g.deltaFP<=0)&(g.lost==0)).mean()))
 save(result,'bootstrap_intervals.csv')
if __name__=='__main__':audit()

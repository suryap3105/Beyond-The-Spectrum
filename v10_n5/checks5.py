from base5 import *
from scipy.stats import rankdata
def verify():
 for key in ['baseline','parents','development']:
  expected=json.loads((W/(key+'.json')).read_text())
  seal(key,[R/k for k in expected])
 required='envelope_roster observability_ceiling wavelength_ablation physical_posteriors envelope_features residual_predictions recovery_comparison ranking_stability calibration_diagnostics distribution_shift shadow_observations qualification_gates adjudication_log identity_resolution spectra_manifest spectral_measurements envelope_annotations'.split()
 for name in required:assert (O/(name+'.csv')).stat().st_size>40,name
 p=table(O/'roles.csv');u=table(O/'residual_predictions.csv');reg=table(O/'identity_resolution.csv')
 assert p.index.is_unique and p.parent.is_unique and reg.index.is_unique
 assert not reg[reg.matched].exclusion.notna().any() and not reg[reg.matched].ZTF.any()
 assert p[p.parent.isin(cases)].role.eq('diagnostic').all()
 assert p.loc[table(O/'adjudication_log.csv').index].role.eq('diagnostic').all()
 assert (p.role.eq('diagnostic')).sum()==17
 assert not p[p.role.isin(['crossfit','cal','cut'])][['shared_host','close']].any().any()
 assert not set(p.index)&set(table(T/'roster.csv').index)
 assert not set(p.index)&set(table(Q/'sensitivity/panel.csv').index)
 assert not set(table(Q/'sensitivity/panel.csv').index)&set(table(T/'roster.csv').index)
 a=table(O/'H_oof.csv').loc[p.index];sp=table(P/'ledger.csv')
 assert (a.native.loc[sp.index]==sp.H_call).all() and a.variance.isna().all()
 np.testing.assert_allclose(a.score.loc[sp.index],sp.H_p_Ibc,equal_nan=True,atol=1.e-7)
 assert set(u.index[u.role=='crossfit'])==set(p.index[p.role.eq('crossfit')&~p.quality])
 v=p.loc[u.index[u.role=='crossfit']];y=v.truth.eq('Ibc').values
 assert len(v)==869 and y.sum()==45
 np.testing.assert_allclose(u.H_p.loc[v.index],sp.H_p_Ibc.loc[v.index],equal_nan=True,atol=1e-7)
 for pre in ['','short_']:
  r=pd.read_csv(O/(pre+'recovery_comparison.csv'))
  f=table(O/(pre+'residual_predictions.csv'))
  rep=pd.read_csv(O/(pre+'bootstrap_scores.csv.gz'))
  assert rep.groupby('oid').size().eq(20).all() and not rep.duplicated(['oid','seed']).any()
  assert (rep.env.between(-1e-8,1+1e-8)).all()
  assert not rep[['H','conditional','residual','equal','evidence']].isna().any().any()
  for row in r.query("panel=='OOF' and rule=='equal_FPR'").itertuples():
   score=f.loc[v.index,row.method].values
   sel=rankcall(score,y,row.budget);assert sum(y&sel)==row.TP and sum(sel&~y)==row.FP<=824*row.budget//1410
   if row.method=='H':assert row.TP==(12 if row.budget==32 else 13)
  for row in pd.read_csv(O/(pre+'frozen_cuts.csv')).itertuples():
   q=f[f.role=='cut'];neg=q.loc[p.loc[q.index,'truth']!='Ibc','p_'+row.method]
   assert len(neg)==295
   for b in [32,56]:
    assert abs(np.sort(neg)[::-1][295*b//1410]-getattr(row,'cut'+str(b)))<1.e-9
  s=pd.read_csv(O/(pre+'ranking_stability.csv'))
  assert len(s.query("panel=='OOF' and method=='conditional'"))==190
 c=pd.read_csv(O/'physical_posteriors.csv').dropna(subset=['P_SE'])
 assert np.allclose(c.P_SE+c.P_SNEC,1)
 for k in ['MHe','MNi','Msum','vmax']:
  assert (c[k+'_low']<=c[k+'_med']).all() and (c[k+'_med']<=c[k+'_high']).all()
 q=pd.read_csv(O/'predictive_checks.csv.gz');assert (q.day>14).all() and q.day.max()<45.00001
 s=pd.read_csv(O/'shadow_observations.csv')
 assert s.receipt_mjd.isna().all() and s.net_utility.isna().all()
 g=s[s.action.isin(['g','r'])]
 assert np.allclose(g.gross_U,g.available_p*g.delta_U_given_return,equal_nan=True)
 assert (s.observed_mjd.dropna()<61375).all()
 assert s[s.preferred_if_free].groupby(['oid','budget']).size().max()==1
 assert not pd.read_csv(O/'qualification_gates.csv').advance.any()
 print('PASS: identity, H, exclusions, thresholds, repetitions, posterior, chronology, shadow accounting and gates')
if __name__=='__main__':verify()

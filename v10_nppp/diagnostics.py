from common import *
def summary():
 freeze()
 z=table(out/'deficit45.csv')
 a=read('actions225.csv');g=table(out/'map45.csv')
 h=table(P/'results/event_evidence.csv').loc[z.index]
 np.testing.assert_allclose(z.host_silent,h.silence_host,atol=2e-6)
 a=a[a.action.isin(['colour','early','late'])]
 print('Host active, independent ctx',z.host_active.sum(),z.independent_site_delta.count())
 print('Base gap counts',[(b,(z['D_Ia_'+str(b)]>0).sum(),(z['D_II_'+str(b)]>0).sum()) for b in BUD])
 print('max lower full',a.lo_all.max(),'max probability all',a.prob_all.max())
 print('Available by action',a.groupby('action').agg({'used_by_90':'sum','prob_alert56':'median','prob_all':'max','median_distance':'median'}))
 # Empirical differences on already acquired points are evidence sensitivity, never a claim of further recovery.
 v=read('observed_changes.csv')
 used=v[v.contrast.str.startswith('spent_')]
 change=used.groupby('oid').gain.max().reindex(z.index)
 g['max_spent_gain']=change
 g['evidence_tier']=np.select([g.group.eq('D'),g.measured_response,change.ge(.1),change.isna()],
  ['conflict','extra returns improved','response only in prior history','no paired history'],default='no measured gain of 0.1')
 g['measured_only_group']=np.select([g.group.eq('D'),g.measured_response|change.ge(.1)],['D','B'],default='C')
 print(g.evidence_tier.value_counts().to_string());print(g.measured_only_group.value_counts().to_string())
 save(g.reset_index(),'response_sensitivity.csv')
 def profile(m,key):
  w=m.copy()
  w['date']=np.floor(w.trigger)
  w['week']=np.floor(w.trigger/7)
  return dict(panel=key,n=len(m),per_active_week=w.groupby('week').size().median(),peak_week=w.groupby('week').size().max(),nights_with_trigger=w.date.nunique(),
   snr=w.snr.median(),first_snr=w.first_snr.median(),span=w.span.median(),longest_gap=w.max_gap.median(),median_n=w.n.median(),two_pairs=(w.pairs>=2).mean())
 t=table(O/'taxonomy.csv')
 cov=table(out/'coverage.csv')
 m=table(out/'panel.csv')
 prev=table(O/'validation_parents.csv').query("domain=='ZTF'")
 rows=[]
 for o,r in prev.iterrows():
  d=raw(o,r.ra,r.dec);d=d[(d[:,2]>=3*d[:,3])&np.isfinite(d).all(1)]
  d=d[d[:,0]<=d[0,0]+90]
  assert len(d)==r.n
  rows.append(dict(oid=o,n=r.n,trigger=r.trigger,snr=np.median(d[:,2]/d[:,3]),first_snr=d[0,2]/d[0,3],span=np.ptp(d[:,0]),max_gap=np.diff(d[:,0]).max(),pairs=len(pairs(d))))
 s=pd.DataFrame([profile(cov.loc[t.index[~t.quality]].join(t.trigger),'development'),profile(pd.DataFrame(rows),'ZTF_previous'),
   profile(cov.loc[m.index].join(m.trigger),'2025'),profile(cov.loc[m.index[m.panel.eq('later')]].join(m.trigger),'later')])
 save(s,'sampling_shift.csv');print(s.round(3).to_string(index=False))
 rng=np.random.default_rng(888)
 intervals=[];changes=[]
 for path in [out,out/'sensitivity']:
  a=table(path/'panel.csv')
  d=pd.read_csv(path/'forecasts.csv.gz')
  for (k,b),v in d.groupby(['action','budget']):
   y=v.observed.astype(int).values
   ix=rng.integers(0,len(v),(2500,len(v)))
   for base in ['constant','gap_only']:
    delta=(v.predicted.values-y)**2-(v[base].values-y)**2
    lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
    intervals.append(dict(panel=path.name,action=k,budget=b,vs=base,n=len(v),difference=delta.mean(),low=lo,high=hi))
  states=pd.read_csv(path/'replay_states.csv.gz')
  for (k,b),v in states.groupby(['method','budget']):
   u=a[a.truth.eq('Ibc')].copy()
   for x in 'AB':
    g=v[v.history.eq(x)&v.first_alert].set_index('oid')
    u[x]=u.index.isin(g.index)
   for name,p in u.groupby('branch'):
    changes.append(dict(panel=path.name,method=k,budget=b,branch=name,n=len(p),before=sum(p.A),after=sum(p.B),gained=sum(p.B&~p.A),lost=sum(p.A&~p.B)))
 save(pd.DataFrame(changes),'subtype_cost.csv')
 ci=pd.DataFrame(intervals);save(ci,'forecast_intervals.csv')
 print(ci.query("budget==56 and vs=='gap_only'").round(6).to_string(index=False))
if __name__=='__main__':summary()

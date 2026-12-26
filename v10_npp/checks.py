"""Verification, independent uncertainty and administrative timing sensitivity."""
from build import *
from scipy.stats import rankdata
from policy import scored,persistent
from interventions import clocks
from validate import sha,seal
import platform,importlib.metadata
def paired_auc(z,t):
 g=z.loc[t.index]
 p=t.truth=='Ibc';n=t.truth=='II'
 x=np.array([(g[k+'_Ibc']/(g[k+'_Ibc']+g[k+'_II'])).values for k in ['broad','sub']])
 a=x[:,p];b=x[:,n]
 dx=(a[:,:,None]>b[:,None,:]).astype(float)+.5*(a[:,:,None]==b[:,None,:])
 v=dx[1]-dx[0];rng=np.random.default_rng(1739)
 vals=[]
 for _ in range(2500):
  i=rng.integers(0,v.shape[0],v.shape[0]);j=rng.integers(0,v.shape[1],v.shape[1])
  vals.append(v[i,:][:,j].mean())
 return dict(change=v.mean(),low=np.quantile(vals,.025),high=np.quantile(vals,.975))
def main():
 seal();clocks()
 a=table(O/'taxonomy.csv');t=a.query('not quality')
 d=table(O/'decisions.csv').loc[t.index];v=table(O/'validation_parents.csv')
 assert t.index.is_unique and t.parent.is_unique and len(t)==1493 and len(table(O/'ibc83.csv'))==83
 assert not set(v.index)&set(a.index)
 assert cKDTree(sky(table(R/'v101s/results/joint_parents.csv'))).query(sky(v))[0].min()*206265>3
 assert (d.truth==t.truth).all() and t.classification_receipt_mjd.isna().all()
 assert (sum(d.H_alert&(d.truth=='Ibc')),sum(d.H_alert&(d.truth!='Ibc')))==(9,12)
 assert d.branch.isin(labels).all()
 assert len(table(O/'counterfactual41.csv'))==41 and len(table(O/'counterfactual15.csv'))==15
 q=pd.read_csv(O/'scores.csv.gz')
 for i,k in enumerate(['Ia','II','Ibc']):
  assert np.allclose(q[['child_'+s for s in groups[i]]].sum(axis=1),q['sub_'+k],atol=1e-10)
 assert np.allclose(q[['sub_Ia','sub_II','sub_Ibc']].sum(1),1.)
 for k,z in q.groupby('rotation'):
  assert not set(z[z.role=='threshold'].oid)&set(z[z.role=='evaluation'].oid)
 assert len(q.query("role=='evaluation' and kind=='stream'"))==1493*6
 ext=pd.read_csv(O/'external_rotations.csv.gz')
 assert set(ext.oid)==set(v.index)
 z=ext.query("day==90").groupby('oid').mean(numeric_only=True)
 intervals=[dict(group='development',**paired_auc(d,t))]
 for name in ['OSC','ZTF']:intervals.append(dict(group=name,**paired_auc(z,v[v.domain==name])))
 write(pd.DataFrame(intervals),'auc_intervals.csv');print(intervals)
 reports=pd.read_csv(S/'public_reports.csv',index_col='parent')
 times=(pd.to_datetime(reports.utc,utc=True)-pd.Timestamp('1858-11-17',tz='UTC')).dt.total_seconds()/86400
 date=t.parent.map(times)
 qs=q.query("role=='evaluation' and kind=='stream'")
 c=pd.read_csv(O/'sequential_cuts.csv');timing=[]
 for b in cfg['budget']:
  pred=scored(qs,c,'sub',b)
  for meth in ['fixed','time','ratio','queue']:
   w=persistent(pred,t.trigger,t.classification_receipt_mjd,meth,b)
   old=w[w.first_alert].set_index('oid')
   r=persistent(pred,t.trigger,date,meth,b)
   new=r[r.first_alert].set_index('oid')
   timing.append(dict(budget=b,policy=meth,verified_receipts=0,public_reports=date.notna().sum(),
    actual_replay=len(old),public_sensitivity=len(new),suppressed=len(set(old.index)-set(new.index)),
    replacement=len(set(new.index)-set(old.index)),last_issue_mjd=old.mjd.max(),end_mjd=w.mjd.max()))
 write(pd.DataFrame(timing),'receipt_sensitivity.csv')
 # Preserve the legacy context-fusion comparator as a separate diagnostic.
 fixed=qs.set_index('oid')
 fusions=[]
 for b in cfg['budget']:
  cut=fixed['fusion_cut'+str(b)]
  for k in ['fusion','counter']:
   hit=fixed[fixed[k+'_Ibc']>=cut].index.unique()
   print(k,b,'unique',t.loc[hit].truth.value_counts().to_dict())
   fusions.append(dict(model=k,budget=b,TP=sum(t.loc[hit].truth=='Ibc'),FP=sum(t.loc[hit].truth!='Ibc')))
 write(pd.DataFrame(fusions),'legacy_stream.csv')
 if (O/'forced_scores.csv').exists():
  f=pd.read_csv(O/'forced_scores.csv')
  for r in f[f.kind=='original'].itertuples():
   assert abs(d.at[r.oid,'sub_Ibc']-r.sub_Ibc)<1.e-7
  for o,g in f[f.kind.str.startswith('equal')].groupby('oid'):
   assert len(g)==2 and g.n.nunique()==1 and g.span.nunique()==1
 s=pd.read_csv(O/'development_sequential.csv').query("day==90")
 assert (s[s.policy=='queue'].FP<=s[s.policy=='queue'].budget).all()
 paths=list(S.rglob('*'))+list(D.glob('*.py'))+[D/'protocol.json',D/'seal.json',N/'features.csv',N/'bank.npz',N/'likelihoods.csv',N/'observed.joblib',N/'hosts.csv',
  P/'results/frames.joblib',P/'results/ledger.csv',P/'results/event_evidence.csv',P/'results/remaining45.csv',P/'results/host_context.csv',
  P/'results/visits.csv.gz',P/'sources/snia_data.csv',R/'v101s/results/joint_parents.csv',R/'v101_102r/sources/wise.csv']
 inputs={p.relative_to(R).as_posix():sha(p) for p in sorted(paths) if p.is_file()}
 info=dict(passed=True,development=len(t),independent=len(v),inputs=len(inputs),states=125412,
  python=platform.python_version(),libraries={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','astropy','joblib']})
 (D/'snapshot.json').write_text(json.dumps(inputs,indent=2))
 (O/'checks.json').write_text(json.dumps(info,indent=2))
 print('Passed',info)
if __name__=='__main__':main()

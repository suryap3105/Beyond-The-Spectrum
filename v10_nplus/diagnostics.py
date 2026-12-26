from nplus_common import *
from scipy.stats import fisher_exact
from assess_plus import precision
def run():
 a=pd.read_csv(out/'event_evidence.csv',index_col='oid')
 d=pd.read_csv(out/'panel.csv.gz')
 print('H reference')
 x=scores()['H'].loc[a.index];p=a.truth=='Ibc'
 print('calls',sum(x.decision.eq(2)&p),sum(x.decision.eq(2)&~p),'TP at 32,56',[at_budget(p.to_numpy(),x.score.to_numpy(),b) for b in [32,56]])
 print('precision',[precision(*x) for x in [(9,12),(24,53),(18,32),(50,56),(50,32),(50,33)]])
 # Use the earlier of the observed spectral dates (no classification receipt inferred).
 date=np.floor(pd.concat([a.spec_obs.where(~a.unresolved_identity),a.archive_day+a.trigger],axis=1).min(axis=1))-a.trigger
 d=d[d.arm!='H0'].copy()
 d['prior']=d.day<d.oid.map(date)
 log=[]; first=[]
 for (key,arm),q in d.groupby(['model','arm']):
  for b in cfg['budgets']:
   s=q[q.p_Ibc>=q['cut'+str(b)]]
   day=s.groupby('oid').day.min()
   snap=q[q.prior].sort_values('day').drop_duplicates('oid',keep='last').set_index('oid')
   pos=snap.y==2
   ok=snap.p_Ibc>=snap['cut'+str(b)]
   first.append(pd.DataFrame(dict(model=key,arm=arm,budget=b,oid=a.index,day=day.reindex(a.index).values,
    spectral_date_lower=date.values,before=day.reindex(a.index).lt(date).values)))
   log.append(dict(model=key,arm=arm,budget=b,n=len(snap),Ibc=sum(pos),tp=sum(pos&ok),fp=sum(~pos&ok),
      everTP=sum(day.lt(date)&p),everFP=sum(day.lt(date)&~p),targets=sum(snap.target&ok)))
 write(pd.DataFrame(log),'before_spectrum.csv')
 first=pd.concat(first)
 write(first,'first_alert.csv.gz')
 f=first.query("model=='fusion' and arm=='F' and budget==56").set_index('oid')
 a['first_checkpoint']=f.day
 a['first_before_spectrum']=f.before
 a['date_known']=date.notna()
 # Give each case one primary review task without changing its decision.
 a['review']=np.select([a.dr2_label_disagreement|a.unresolved_identity,a.dr2_peculiar&a.DR2_name_matches,
  a.below_silence_host&a.full_fusion_call,a.dust_sensitive&a.full_fusion_call,a.truth.eq('II')&a.full_fusion_call,
  a.argmax.ne('Ibc')&a.full_fusion_call],
  ['verify identity or label','inspect peculiar Ia spectrum','verify host and redshift','verify extinction and photometric calibration',
   'inspect hydrogen evidence and late evolution','audit low decision threshold and calibration'],'inspect spectral morphology')
 for tag,x in [('false41',a[a.added&~p]),('gains15',a[a.added&p]),('target52',a[a.target])]:
  write(x.reset_index(),tag+'.csv')
  print(tag,len(x),x.date_known.sum(),x.first_before_spectrum.sum(),x.spectrum_files.gt(0).sum())
 print('first',pd.crosstab(a[a.added].first_checkpoint,a[a.added].truth))
 print('prior',pd.DataFrame(log).query("model=='fusion' and budget==56").to_string(index=False))
 print('argmax',pd.crosstab(a[a.added].truth,a[a.added].argmax))
 print('threshold distribution')
 print(a[a.added&~p].p_Ibc.describe())
 print('diagnostic',pd.crosstab(a[a.added].truth,a[a.added].review))
 print('analogues')
 v=pd.read_csv(out/'analogues.csv')
 print([(a.at[o,'parent'],a.at[u,'parent']) for o,u in zip(v.oid,v.other) if a.at[u,'added'] and o<u])
 print('full fusion interventions')
 rows=[]
 for variant in ['p_Ibc','silence_host','mask_z','audit_z','dust_lower','dust_higher','dust_zero']:
  new=(a[variant]>=a.cut56)&~a.H_call
  rows.append(dict(setting=variant,addTP=sum(new&p),addFP=sum(new&~p),loseTP=sum(~new&a.added&p),
   removeFP=sum(~new&a.added&~p),otherTP=sum(new&~a.added&p),otherFP=sum(new&~a.added&~p)))
 print(pd.DataFrame(rows).to_string(index=False));write(pd.DataFrame(rows),'interventions.csv')
 print('verified',end=' ')
 u=pd.read_csv(out/'spectra.csv').query("verified")
 print(len(u),u.oid.nunique(),u[(u.n_before>0)&(u.n_after>0)].oid.nunique(),u[u.H_p_Ia>=.9].oid.nunique())
 print('subtype',pd.crosstab(a[a.DR2_name_matches&~a.H_call&~p].sub_type,a[a.DR2_name_matches&~a.H_call&~p].added))
 print('unresolved',a[a.dr2_label_disagreement|a.unresolved_identity][['parent','iau_name','sn_type','subtype']])
if __name__=='__main__':run()

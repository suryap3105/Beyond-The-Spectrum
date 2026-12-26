"""Supplementary searches and public-clock bounds. These do not change any scored prediction."""
from build import *
from policy import scored,persistent
from scipy.stats import binomtest
def archive():
 h,Y,sp,ids=data();_,full,*_=joblib.load(N/'observed.joblib')
 a=table(O/'residual45.csv')
 b=pd.read_csv(S/'forced.csv')
 b=b[(b.mag>0)&(b.mag<40)&b.e_mag.between(0,.362,inclusive='neither')&b.procstatus.eq(0)&b.sciinpseeing.between(.1,5)&
     b.isdiffpos.eq(1)&~b.dubious.eq(True)].sort_values('mjd').drop_duplicates(['oid','pid','fid'])
 records=[]
 for o,r in a.iterrows():
  if r.track not in ['constrain phase','repeat paired g/r']:continue
  d=full[o];t=d[0,0];x=raw(o,h.at[o,'ra'],h.at[o,'dec'])
  x=more(x[(x[:,2]>=3*x[:,3])&(x[:,0]>=t-30)&(x[:,0]<=t+120)],d)
  v=b[b.oid==o].copy()
  v=v[np.linalg.norm(sky(v)-sky(h.loc[[o]]),axis=1)*206265<=3]
  f=10**(.4*(27.5-v.mag));q=np.c_[v.mjd,v.fid-1,f,f*.4*np.log(10)*v.e_mag]
  q=q[(q[:,2]>=3*q[:,3])&(q[:,0]>=t-30)&(q[:,0]<=t+120)]
  q=more(q,np.vstack([d,x]))
  # Broker forced and detection records for the same visit can use slightly different mid-times.
  q=more_near(q,np.vstack([d,x]))
  z=np.vstack([d,x,q]);z=z[z[:,0].argsort()]
  z0=z[(z[:,0]>=t)&(z[:,0]<=t+90)]
  info=observe(z,np.zeros(3));info0=observe(z0,np.zeros(3))
  records.append(dict(oid=o,parent=r.parent,track=r.track,extra_direct=len(x),unique_forced=len(q),original_n=len(d),
    new_n=len(z),paired90=info0['repeat'],paired_extended=info['repeat'],pairs_extended=info['colours'],
    peak_after=info['peak'],rise_after=info['rise'],decline_after=info['decline']))
 t=pd.DataFrame(records)
 print(t.groupby('track')[['unique_forced','paired90','paired_extended']].sum())
 print(t[t.unique_forced>0].to_string(index=False))
 write(t,'additional_measurements.csv')
 c=pd.read_csv(O/'colour_pairs.csv')
 for name,g in c.groupby('truth'):
  x=g.sub_delta.to_numpy();v=np.random.default_rng(1739).choice(x,(3000,len(x)))
  print(name,len(g),sum(x>0),np.median(x),np.quantile(np.median(v,axis=1),[.025,.975]),binomtest(sum(x>0),len(x)).pvalue)
def more_near(q,d):
 if not len(q):return q
 return q[~((abs(d[:,0]-q[:,None,0])<.003)&(d[:,1]==q[:,None,1])).any(1)]
def clocks():
 tax=table(O/'taxonomy.csv').query('not quality')
 times=pd.read_csv(S/'public_reports.csv',index_col='parent')
 times['mjd']=(pd.to_datetime(times.utc,utc=True)-pd.Timestamp('1858-11-17',tz='UTC')).dt.total_seconds()/86400
 tax['public']=tax.parent.map(times.mjd)
 states=pd.read_csv(O/'development_states.csv.gz')
 w=states[states.first_alert&states.oid.isin(tax[tax.public.notna()].index)].copy()
 w['report_mjd']=w.oid.map(tax.public);w['alert_before_report']=w.mjd<w.report_mjd
 w['parent']=w.oid.map(tax.parent);w['truth']=w.oid.map(tax.truth)
 write(w,'registry_sensitivity.csv')
 # Exercise verified receipts before and after firing. Duplicate updates never repeat the escalation.
 d=pd.DataFrame([dict(oid=o,day=t,score=.85,staticcut=.5,timecut=.5,lr=1.,lrcut=.4,n=4) for t in days for o in ['a','b','c']])
 for method in ('fixed','time','ratio','queue'):
  rows=persistent(d,pd.Series(dict(a=1.,b=1.,c=1.)),pd.Series(dict(a=1.,b=5.,c=np.nan)),method,3)
  assert set(rows.loc[rows.first_alert,'oid'])=={'b','c'}
  assert rows[rows.oid.eq('b')&rows.day.gt(0)].state.eq('resolved').all()
  assert rows[rows.oid.eq('a')].state.eq('resolved').all()
  assert rows.first_alert.sum()==2
 for name in ['development','ZTF','OSC']:
  path=O/(name+'_states.csv.gz')
  if not path.exists():continue
  x=pd.read_csv(path);f=x[x.first_alert]
  assert not f.duplicated(['model','policy','budget','oid']).any()
  assert x.groupby(['model','policy','budget','oid']).size().eq(6).all()
  print('state checks passed for',name,len(x))
if __name__=='__main__':archive();clocks()

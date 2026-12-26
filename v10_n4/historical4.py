"""Post-freeze historical sensitivity. Exactly reproduce the original full-history rotation probabilities."""
from lib4 import *
from axes4 import learn,sky4
from gp4 import curve
def inputs():
 m=table(Q/'sensitivity/panel.csv')
 src=R/'v10_nppp/sources'
 raw=pd.concat([pd.read_csv(p,dtype={'pid':str}) for p in sorted(src.rglob('*.csv.gz'))],ignore_index=True)
 a=raw[raw.oid.isin(m.index)].copy()
 sep=np.linalg.norm(sky4(a)-sky4(m.loc[a.oid]),axis=1)*206265
 a=a[(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&
      a.isdiffpos.eq(1)&a.rb.ge(.55)&~a.dubious.eq(True)].sort_values(['mjd','pid']).drop_duplicates(['oid','pid','fid'])
 flux=10**(.4*(27.5-a.magpsf));a['F']=flux;a['sigma']=flux*.4*np.log(10)*a.sigmapsf
 w=pd.read_csv(T/'nuisance.csv')
 records=[]
 for o,v in a[a.F>=3*a.sigma].groupby('oid'):
  d=np.c_[v.mjd,v.fid-1,v.F,v.sigma];d=d[d[:,0]-d[0,0]<=90]
  assert len(d)==m.at[o,'n'] and abs(d[0,0]-m.at[o,'trigger'])<1e-6
  records.append(curve(o,d,m.at[o,'ebv'],w.z.values,w.iloc[:,5:].values))
 assert len(records)==len(m)
 save(pd.DataFrame(records),'historical_features.csv.gz')
def main():
 if 'scores' not in sys.argv:inputs()
 h=table(T/'roles.csv')
 a=pd.read_csv(T/'trajectories.csv.gz').query("arm=='full'").set_index('oid')
 m=table(Q/'sensitivity/panel.csv');fresh=table(T/'roster.csv')
 assert not set(m.index)&set(fresh.index)
 ids=h.index.append(fresh.index).append(m.index)
 a=pd.concat([a,table(T/'historical_features.csv.gz')]).loc[ids]
 y=h.y.reindex(ids,fill_value=-1).values
 params=pd.read_csv(T/'scale.csv').query("history=='full' and model=='rest' and calibration=='logistic'").iloc[0]
 w=np.array(params.coef.split(),float)
 prev=pd.read_csv(T/'axis_scores.csv.gz').query("history=='full' and model=='rest' and calibration=='logistic'")
 valid=a.nights.ge(2)&a.sn3.ge(2)
 tr=h.role.eq('crossfit').reindex(ids,fill_value=False).values&valid.values
 oof=h.fold.reindex(ids,fill_value=-1).values
 records=[];summary=[]
 base=table(Q/'panel.csv')
 for k in range(5):
  x=[learn(a,y,tr&(oof!=k),j,'rest') for j in [0,1]]
  p=expit(logit(x[0])*w[1]+w[0]);r=expit(logit(x[1])*w[3]+w[2])
  now=pd.DataFrame(dict(oid=ids,rotation=k,CC=p,envelope=r,Ibc=p*r,usable=valid.values)).set_index('oid')
  v=prev[prev.rotation.eq(k)].set_index('oid')
  np.testing.assert_allclose(now.loc[v.index,'Ibc'],v.Ibc,atol=1e-7)
  records.append(now.loc[m.index].reset_index())
  print('verified',k,flush=True)
 f=pd.concat(records);save(f,'historical_scores.csv.gz')
 for k,z in [(str(k),s.set_index('oid')) for k,s in f.groupby('rotation')]+[('mean',f.groupby('oid').mean(numeric_only=True))]:
  for name,g in [('transfer',base),('enriched',m)]:
   u=z.loc[g.index];p=u.Ibc.where(u.usable.eq(1),-1.).values;truth=g.truth.eq('Ibc').values
   for b in [32,56]:
    for method in ['frozen','equal_FPR']:
     call=p>params['cut'+str(b)] if method=='frozen' else rankcall(p,truth,b)
     summary.append(dict(panel=name,rotation=k,budget=b,rule=method,**metrics(truth,call)))
 q=pd.DataFrame(summary);save(q,'historical_transfer.csv')
 print(q.query("panel=='transfer' and rule=='frozen'").round(4).to_string(index=False))
if __name__=='__main__':main()

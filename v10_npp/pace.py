"""Post-validation development stress check. Never feed this variant to the locked validation."""
from build import *
from policy import scored
from astropy.time import Time
def run():
 d=pd.read_csv(O/'scores.csv.gz').query("role=='evaluation' and kind=='stream'")
 a=table(O/'taxonomy.csv').query('not quality')
 assert len(a)==1493 and a.classification_receipt_mjd.isna().all()
 r=pd.read_csv(O/'sequential_cuts.csv')
 all_visits=[];reports=[]
 for b in cfg['budget']:
  s=scored(d,r,'sub',b)
  s['mjd']=np.ceil(s.oid.map(a.trigger)+s.day)
  s['ratio']=(s.score/(1-s.score))/(s.staticcut/(1-s.staticcut))
  s=s.sort_values(['mjd','ratio','oid'],ascending=[True,False,True])
  for method in ['cap','paced']:
   seen=set();used=set();log=[]
   for when,g in s.groupby('mjd',sort=True):
    seen.update(g.oid)
    ceiling=b if method=='cap' else int(np.ceil(b*len(seen)/1493))
    for v in g.itertuples():
     if v.oid in used or v.n<3 or v.ratio<1 or len(used)>=ceiling:continue
     used.add(v.oid)
     log.append(dict(oid=v.oid,policy=method,budget=b,day=v.day,mjd=when,slot=len(used),available=ceiling))
   z=pd.DataFrame(log)
   assert z.oid.is_unique and len(used)<=b and (z.slot<=z.available).all()
   all_visits+=log
   cost=a.loc[z.oid].truth.ne('Ibc').sum()
   reports.append(dict(budget=b,policy=method,TP=len(used)-cost,FP=cost,last=Time(z.mjd.max(),format='mjd').iso[:10],
    end=Time(s.mjd.max(),format='mjd').iso[:10],unspent=b-len(used)))
 write(pd.DataFrame(all_visits),'paced_alerts.csv')
 write(pd.DataFrame(reports),'pacing.csv')
 print(pd.DataFrame(reports).to_string(index=False))
if __name__=='__main__':run()

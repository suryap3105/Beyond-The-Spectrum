"""No subtype, label, spectrum, redshift or classification timestamp is read."""
from lib4 import *
from intake4 import sky,batches
def main():
 x=table(S4/'pool.csv')
 assert 'type' not in x and x.peak.lt(61344).all()
 files=sorted(S4.glob('*.csv.gz'));assert len(files)==len(batches())
 a=pd.concat([pd.read_csv(f,dtype={'pid':str}) for f in files],ignore_index=True)
 assert a.mjd.lt(61375).all() and set(a.oid)<=set(x.index)
 sep=np.linalg.norm(sky(a)-sky(x.loc[a.oid]),axis=1)*206265
 a=a[(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&a.isdiffpos.eq(1)&a.rb.ge(.55)&~a.dubious.eq(True)].sort_values(['mjd','pid']).drop_duplicates(['oid','pid','fid'])
 a['band']=a.fid-1;a['flux']=10**(.4*(27.5-a.magpsf));a['sigma']=a.flux*.4*np.log(10)*a.sigmapsf
 a=a[a.flux>=3*a.sigma]
 x['trigger']=a.groupby('oid').mjd.min()
 x['reason']=np.select([x.trigger.isna(),x.trigger.le(60465),abs(x.trigger-x.peak)>60],['no trigger','early trigger','peak mismatch'],'include')
 save(x.reset_index(),'screen.csv');m=x[x.reason=='include'].copy()
 a=a[a.oid.isin(m.index)&(a.mjd-a.oid.map(m.trigger)<=90)]
 m['n']=a.groupby('oid').size()
 m['full90']=m.trigger+90<61375
 m['horizon']=np.minimum(90.,61375-m.trigger)
 m['supported']=a.assign(night=np.floor(a.mjd)).groupby('oid').night.nunique().ge(2)
 m['V11_eligible']=False
 assert m.parent.is_unique and m.index.is_unique and cKDTree(sky(m)).query(sky(m),2)[0][:,1].min()*206265>3
 save(m.reset_index(),'roster.csv');save(a[['oid','mjd','band','flux','sigma','pid']],'visits.csv.gz')
 lock_data()
 print(x.reason.value_counts(),m.groupby('panel')[['n','full90','supported']].agg(['size','sum']))
if __name__=='__main__':main()

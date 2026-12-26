from pathlib import Path
import sys,io,re,time,requests
from concurrent.futures import ThreadPoolExecutor
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'v10_npp'))
from registry import *
cache=W/'sources'/'supplement'
cache.mkdir(exist_ok=True)
def roster():
 src=R/'v101_102e/sources'
 b=pd.read_csv(src/'bts2025.gz').set_index('ZTFID')
 b['parent']=norm(b.IAUID)
 t=pd.DataFrame(json.load(gzip.open(src/'sn2025.gz'))).rename(columns=lambda k:k[2:]).rename(columns={'declination':'dec'})
 t['parent']=norm(t.fullname)
 t=t.drop_duplicates(['parent','type','ra','dec'])
 t=t[~t.parent.duplicated(False)].set_index('parent')
 x=b[~b.index.duplicated(False)&~b.parent.duplicated(False)&b.parent.str.match('^2025[a-z]+$')&b.type.str.startswith('SN I',na=False)].copy()
 c=SkyCoord(x.RA,x.Dec,unit=('hourangle','deg'));x['ra']=c.ra.deg;x['dec']=c.dec.deg
 x['ebv']=pd.to_numeric(x.A_V,errors='coerce')/3.1
 x['discovery']=pd.to_datetime(x.parent.map(t.discoverydate),format='mixed').apply(lambda v:v.to_julian_date()-2400000.5 if pd.notna(v) else np.nan)
 x['sep']=np.linalg.norm(sky(x)-sky(t.reindex(x.parent).replace('nan',np.nan)),axis=1)*206265
 x=x[x.type.eq(x.parent.map(t.type))&x.ebv.between(0,1)&x.sep.le(3)&x.index.str.match('^ZTF[12][0-9][a-z]{7}$')&x.discovery.between(60676,61041,inclusive='left')]
 x=x[cKDTree(sky(x)).query(sky(x),k=2)[0][:,1]*206265>3]
 files=[R/p for p in ['v101s/results/joint_parents.csv','v10/inputs/identity_records.csv.gz','v101s/results/parents.csv','v101s/results/outside_screen.csv','v101_102r/results/roster.csv','v101/sources/v97.csv','v101/sources/bts_screen.csv','v10_npp/results/validation_parents.csv','v10_npp/sources/pool.csv','v10_npp/sources/challenge.csv']]
 for d in sorted(R.glob('v10*')):
  if d==W:continue
  for e in [d,d/'results']:files+=sorted(e.glob('*exclusion*.gz'))
 screen=[]
 back=pd.read_csv(R/'v101_102i/backfill.csv')
 back=back[back.parent.str.startswith('2025')&back.prior&~back.eligible&~back.multi_id&~back.dispute]
 x=x[x.parent.isin(back.parent)&~x.index.isin(table(W/'sources/pool.csv').index)]
 files.append(W/'sources/pool.csv')
 # D's all-year registry includes events outside its Sep 29 boundary.
 # No D draw or broker counterpart is eligible. Retain the registry veto for V11.
 draw=set(pd.read_csv(R/'v101_102d_replication/results/draw.csv',usecols=['parent']).parent)
 x['panel']=np.where(x.discovery>=60948,'later','undrawn')
 x=x[~x.parent.isin(draw)]
 for p in files:
  q=pd.read_csv(p,usecols=lambda k:k in 'protected ambiguous other_archive ra dec aliases parent object_id oid alias_list origin'.split(),low_memory=False)
  if 'aliases' in q and p.parent.name.startswith('v101_102i'):
   exact=set(zip(back.parent+'|'+back.alias_list.fillna(''),back.ra.round(6),back.dec.round(6)))
   keep=[k not in exact for k in zip(q.aliases,q.ra.round(6),q.dec.round(6))]
   q=q[keep]
  if 'd_replication' in str(p):
   q=q[q.origin.ne('registration')|q.parent.isin(draw)]
  if p.name=='bts_screen.csv':q=q[q.protected|q.ambiguous|q.other_archive]
  seen=set()
  for k in ('object_id','parent','oid','aliases','alias_list'):
   if k in q:seen.update(norm(q[k].astype(str).str.split('[|,]').explode()))
  keep=~x.index.str.lower().isin(seen)&~x.parent.isin(seen)
  if 'ra' in q and 'dec' in q:
   pos=q[['ra','dec']].apply(pd.to_numeric,errors='coerce').dropna()
   if len(pos):keep &= cKDTree(sky(pos)).query(sky(x))[0]*206265>3
  screen.append([str(p.relative_to(R)),len(x),int(sum(~keep))]);x=x[keep]
 print(screen,flush=True)
 x.index.name='oid';x=x.sort_index()[['parent','ra','dec','ebv','redshift','discovery','type','panel']]
 print('remaining',len(x));x.to_csv(cache/'pool.csv')
 pd.DataFrame(screen,columns=['veto','before','removed']).to_csv(cache/'veto.csv',index=False)
def download(ids):
 assert all(re.fullmatch('ZTF[12][0-9][a-z]{7}',o) for o in ids)
 sql='SELECT oid,mjd,fid,pid,ra,dec,isdiffpos,dubious,magpsf,sigmapsf,rb FROM ztf.detection WHERE oid IN ('+','.join("'"+o+"'" for o in ids)+') AND fid IN (1,2) AND mjd >= 60676 AND mjd < 61132'
 p=cache/(hashlib.sha256(sql.encode()).hexdigest()+'.csv.gz')
 if not p.exists():
  for trial in range(3):
   try:
    r=requests.get('https://tap.alerce.online/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=200000,QUERY=sql),timeout=(12,65))
    r.raise_for_status();b=r.content.replace(b'\r\r\n',b'\n')
    g=pd.read_csv(io.BytesIO(b));assert set(g.oid)<=set(ids) and len(g)<200000
    p.write_bytes(gzip.compress(b,mtime=0));time.sleep(.6);break
   except Exception as e:print(str(e)[:125]);time.sleep(3+trial*4)
 if not p.exists():raise RuntimeError('Incomplete download')
 return pd.read_csv(p,dtype={'pid':str})
def batches():
 ids=list(table(cache/'pool.csv').index)
 return [ids[k:k+48] for k in range(0,len(ids),48)]
if __name__=='__main__':
 if 'roster' in sys.argv:roster()
 else:
  with ThreadPoolExecutor(3) as ex:print(sum(map(len,ex.map(download,batches()))))

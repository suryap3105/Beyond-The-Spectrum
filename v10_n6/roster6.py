"""Read only identities, positions, host IDs and observational histories. No subtype fields."""
from core6 import *
from astropy.io import fits
from axes4 import sky4
import re
HEAD=S/'DES-SN5YR_DIFFIMG_HEAD.FITS.gz';PHOT=S/'DES-SN5YR_DIFFIMG_PHOT.FITS.gz'
def norm(x):return re.sub('[^a-z0-9]','',str(x).lower()).removeprefix('sn')
def identities():
 with fits.open(HEAD) as f:
  a=f[1].data
  frame=pd.DataFrame({k:np.array(a[k]).astype(float) for k in ['RA','DEC','HOSTGAL_OBJID','PTROBS_MIN','PTROBS_MAX','MWEBV','HOSTGAL_DDLR','FAKE']})
  frame.columns='ra dec host start end ebv ddlr fake'.split()
  frame['oid']=['des'+v.strip() for v in a['SNID']]
  frame['alias']=[norm(v) for v in a['IAUC']]
 assert len(frame)==31636 and frame.oid.is_unique
 prior=pd.read_csv(R/'v10/inputs/identity_records.csv.gz',low_memory=False,usecols=['source','object_id','parent','ra','dec','aliases','role'])
 old=prior[prior.source.eq('runs/des_rules/des_metadata.csv')]
 frame['known_DES']=frame.oid.isin(old.object_id.map(norm))
 archives=[prior[~prior.source.eq('runs/des_rules/des_metadata.csv')],pd.read_csv(V/'identity_resolution.csv')]
 for path in json.loads((D/'baseline.json').read_text()):
  if any(t in path for t in ['roster','exclusion','parents.csv','panel.csv']):
   q=pd.read_csv(R/path,usecols=lambda k:k in ['ra','dec','parent','oid','object_id','aliases'],low_memory=False)
   if len(q):archives.append(q)
 q=pd.concat(archives,ignore_index=True);seen=set()
 for k in ['object_id','oid','parent','aliases']:
  seen.update(q[k].dropna().astype(str).str.split('[|,]').explode().map(norm))
 pos=q[['ra','dec']].apply(pd.to_numeric,errors='coerce').dropna()
 frame['prior_arcsec']=cKDTree(sky4(pos)).query(sky4(frame))[0]*206265
 frame['peer_arcsec']=cKDTree(sky4(frame)).query(sky4(frame),2)[0][:,1]*206265
 frame['duplicate_host']=frame.host.gt(0)&frame.host.duplicated(False)
 frame['prior_alias']=frame.oid.isin(seen)|(frame.alias.str.len().ge(5)&frame.alias.isin(seen))
 frame['pool']=np.select([frame.fake.ne(0)|~frame.ebv.between(0,1),frame.prior_alias|frame.prior_arcsec.lt(30),frame.duplicate_host|frame.peer_arcsec.lt(3),frame.known_DES],['invalid','prior','ambiguous','history'],'fresh')
 print(frame.pool.value_counts(),frame.alias.head(),flush=True)
 return frame
def run():
 meta=json.loads((S/'des.json').read_text())
 for p in [HEAD,PHOT]:
  spec=next(f for f in meta['files'] if f['key']==p.name)
  assert p.stat().st_size==spec['size']
  with p.open('rb') as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==spec['checksum']
 x=identities()
 rows=[];summ=[]
 with gzip.open(PHOT) as file:
  fits.Header.fromfile(file);hdr=fits.Header.fromfile(file)
  assert [hdr['TTYPE'+str(i)].strip() for i in range(1,10)]==['MJD','BAND','CCDNUM','IMGNUM','FIELD','PHOTFLAG','PHOTPROB','FLUXCAL','FLUXCALERR']
  size=hdr['NAXIS1']
  dt=np.dtype(dict(names=['mjd','band','field','flag','flux','sigma'],formats=['>f8','S2','S12','>i4','>f4','>f4'],offsets=[0,8,16,28,36,40],itemsize=size))
  start=1
  for i in range(0,len(x),512):
   batch=x.iloc[i:i+512];end=int(batch.end.max())
   raw=np.frombuffer(file.read((end-start+1)*size),dtype=dt)
   for r in batch.itertuples():
    if r.pool not in ('fresh','history'):continue
    data=raw[int(r.start)-start:int(r.end)-start+1]
    band=np.char.strip(data['band'])
    ok=((data['flag']&4088)==0)&np.isfinite(data['flux'])&(data['sigma']>0)&np.isfinite(data['sigma'])&(data['mjd']>55000)&(data['mjd']<58500)&np.isin(band,[b'g',b'r',b'i'])
    valid=ok&(data['flux']>=5*data['sigma'])&(band!=b'i')&((data['flag']&4096)>0)
    if not valid.any():continue
    t0=data['mjd'][valid].min()
    ix=np.flatnonzero(ok&(data['mjd']>=t0)&(data['mjd']<=t0+90));ix=ix[np.argsort(data['mjd'][ix])]
    cnt=[sum(band[ix]==k) for k in [b'g',b'r',b'i']]
    nights=len(set(np.floor(data['mjd'][ix])))
    summ.append((r.oid,t0,*cnt,nights,np.ptp(data['mjd'][ix])))
    if min(cnt[:2])<2 or nights<4:continue
    for j in ix:
     d=data[j]
     rows.append((r.oid,d['mjd'],band[j].decode(),d['field'].decode().strip(),d['flux'],d['sigma'],d['flag']))
   start=end+1
   if i%8192==0:print(i,len(summ),len(rows),flush=True)
 u=pd.DataFrame(summ,columns='oid trigger g r i nights span'.split())
 w=x.merge(u,how='left',on='oid');w['eligible']=w.g.ge(2)&w.r.ge(2)&w.nights.ge(4)
 w['matched']=w.eligible&w.i.ge(2)
 d=pd.DataFrame(rows,columns='oid mjd band field flux sigma flag'.split());print(d.field.value_counts().head(14))
 print(w.groupby('pool')[['eligible','matched']].sum())
 save(w,'des_roster.csv');save(d,'des_visits.csv.gz')
 lock('des_prelabel',[O/'des_roster.csv',O/'des_visits.csv.gz',W/'roster6.py',HEAD,PHOT,S/'DES-SN5YR_DIFFIMG.README',*S.glob('des_*.xml')])
if __name__=='__main__':run()

from base5 import *
import re,tarfile
from astropy.coordinates import SkyCoord
from axes4 import sky4
from scipy.ndimage import gaussian_filter1d
def num(v):
 try:return float(v)
 except (TypeError,ValueError):return np.nan
def key(x):return re.sub(r'^(SN|AT)\s*','',str(x).strip()).lower()
def history():
 paths=[R/'v10/inputs/identity_records.csv.gz',T/'roster.csv',R/'v101s/results/joint_parents.csv',R/'v101_102j/registry.csv',Q/'sensitivity/panel.csv',R/'v101_102l/templates.csv',R/'v101s/results/outside_screen.csv',PP/'sources/pool.csv',PP/'sources/challenge.csv']
 paths.extend(R/p for p in json.loads((W/'baseline.json').read_text()) if 'exclusion' in p or 'roster' in p or 'parents.csv' in p)
 names=set();pos=[]
 for p in sorted(set(paths)):
  q=pd.read_csv(p,low_memory=False,usecols=lambda k:k in 'object_id name oid parent aliases alias_list ra dec'.split())
  for k in ['object_id','name','oid','parent','aliases','alias_list']:
   if k in q:names.update(q[k].dropna().astype(str).str.split('[|,]').explode().map(key))
  if {'ra','dec'}<=set(q):pos.append(q[['ra','dec']].apply(pd.to_numeric,errors='coerce').dropna())
 return names,cKDTree(sky4(pd.concat(pos)))
def label(k):
 a=k.lower().replace('sn ','').replace(' ','').replace('-','')
 if a in ['iip','iil','ii','iin','iib','iipl']:return 'II'
 if a in ['ib','ic','ib/c','ibn','icbl','ibc','ibpec','icpec']:return 'Ibc'
 if a in ['ia','iax','ia02cx','ia91bg','ia91t','ia99aa','iapec','ia00cx','ianorm']:return 'Ia'
 return ''
def measure(w,f):
 # Absorption windows. A local minimum is not an identified line.
 j=np.argsort(w);w=w[j];f=f[j];ret={}
 for tag,line,l,r in [('Si',6355,5950,6280),('He',5876,5510,5820),('H',6563,6190,6500),('He7065',7065,6680,7010),('Hb',4861,4590,4810)]:
  x=w[(w>=l-90)&(w<=r+90)]
  if len(x)<12 or np.diff(x).max()>45 or min(x)>l-50 or max(x)<r+50:continue
  g=np.arange(l-60,r+61,2)
  y=gaussian_filter1d(np.interp(g,w,f),7)
  a=np.median(y[g<l]);b=np.median(y[g>r])
  if min(a,b)<=0 or max(a,b)>5*min(a,b):continue
  inside=(g>=l)&(g<=r)
  rel=1-y[inside]/np.interp(g[inside],[l-30,r+30],[a,b]);k=rel.argmax()
  if not -.2<rel[k]<1:continue
  ret[tag+'_area']=np.trapz(rel,g[inside]);ret[tag+'_depth']=rel[k]
  if 6<k<len(rel)-7 and rel[k]>.08:
   v=g[inside][k];ret[tag+'_vproxy']=299792.458*(line**2-v**2)/(line**2+v**2)
 return ret
def bands(b):
 return 'UV' if b.lower() in ['uvw1','uvw2','uvm2','w1','w2','m2'] and b not in ['W1','W2'] else 'NIR' if b in ['J','H','K','Ks',"K'"] else 'opt' if b in 'U B V R I g r i z u g’ r’ i’ Rc Ic'.split() else 'other'
def archival():
 old,tree=history();rows=[];spec=[];phot=[];measurements=[];pack=O/'blind';pack.mkdir(exist_ok=True)
 for p in sorted(S.glob('SN[0-9]*.json.gz')):
  raw=json.load(gzip.open(p));a=next(iter(raw.values()))
  if isinstance(a,str) and 'name' in raw:a=raw
  if not isinstance(a,dict):raise ValueError(p)
  def val(k):return a.get(k,[{}])[0].get('value','')
  name=p.name.split('.')[0];o=key(name)
  aliases={key(u['value']) for u in a.get('alias',[])}|{o}
  flags=[]
  if aliases&old:flags.append('prior alias')
  if key(a['name'])!=o:flags.append('name mismatch')
  try:
   c=SkyCoord(val('ra'),val('dec'),unit=('hourangle','deg'))
   ra,dec=c.ra.deg,c.dec.deg;dist=tree.query(c.cartesian.xyz.value)[0]*206265
   if dist<=30:flags.append('sky proximity')
  except Exception:ra=dec=dist=np.nan;flags.append('no position')
  cl=[u['value'] for u in a.get('claimedtype',[])]
  labs={label(v) for v in cl} - {''};lab=label(val('claimedtype'))
  if not lab or len(labs)!=1 or any('slsn' in v.lower() for v in cl):flags.append('type outside or ambiguous')
  z=num(val('redshift'));ps=[]
  for v in a.get('photometry',[]):
   if v.get('u_time')!='MJD' or v.get('host') or v.get('model') or not v.get('band'):continue
   t,m,e=[num(v.get(k)) for k in ('time','magnitude','e_magnitude')]
   if not (np.isfinite(t+m) and t<58000+500):continue
   b=v['band'];ps.append(dict(oid=o,mjd=t,band=b,region=bands(b),mag=m,err=e,limit=bool(v.get('upperlimit')),system=v.get('system'),source=v.get('source')))
  phot.extend(ps)
  good=[x for x in ps if x['err']>0 and not x['limit']]
  opt=[x for x in good if x['region']=='opt']
  peak=min(opt,key=lambda d:d['mag'])['mjd'] if opt else np.nan
  count=bracket=0
  for i,v in enumerate(a.get('spectra',[])):
   t=num(v.get('time'))
   if v.get('u_time')!='MJD' or not 48000<t<58500 or v.get('u_wavelengths')!='Angstrom' or not 0<z<.5 or v.get('restframe'):continue
   try:d=np.asarray([u[:2] for u in v['data']],float)
   except (ValueError,KeyError):continue
   if d.ndim!=2 or d.shape[1]!=2:continue
   d=d[np.isfinite(d).all(axis=1)&(d[:,0]>0)]
   if len(d)<100 or np.ptp(d[:,0])<1800:continue
   w=d[:,0]/(1+z);f=d[:,1];scale=np.percentile(abs(f),90)
   if scale<=0:continue
   code=hashlib.sha256(('blind-n5-'+o+str(i)).encode()).hexdigest()[:13]
   m=measure(w,f)
   before=sum(x['mjd']<t for x in opt);after=sum(x['mjd']>t for x in opt)
   if before and after:bracket+=1
   count+=1
   spec.append(dict(oid=o,code=code,archive='OSC',file=p.name,index=i,mjd=t,source=v.get('source'),instrument=v.get('instrument'),z=z,n_before=before,n_after=after,rest_from_sampled_max=(t-peak)/(1+z),phase_error=np.nan,classification_available=np.nan))
   measurements.append(dict(code=code,**m))
   if not flags and before and after and bracket==1:
    pd.DataFrame(dict(rest_angstrom=w,relative_flux=f/scale)).to_csv(pack/(code+'.csv'),index=False,float_format='%.9g')
  rows.append(dict(oid=o,parent=o,ra=ra,dec=dec,aliases='|'.join(sorted(aliases)),nearest_prior_arcsec=dist,exclusion='|'.join(flags),truth=lab,branch=val('claimedtype'),all_types='|'.join(cl),source=p.name,z=z,z_source=str(a.get('redshift',[])[:1]),ebv=num(val('ebv')),host=val('host'),host_confidence='unverified',spectra=count,bracketed=bracket,phot=len(ps),usable_opt=len(opt),UV=sum(x['region']=='UV' for x in good),NIR=sum(x['region']=='NIR' for x in good),ZTF=False))
 q=pd.DataFrame(rows);assert q.oid.is_unique
 x=q.dropna(subset=['ra','dec']);dup=cKDTree(sky4(x)).query(sky4(x),2)[0][:,1]*206265<30
 q.loc[x.index[dup],'exclusion']+='|close peer'
 ids=q.set_index('oid').aliases.str.split('|').explode();q.loc[q.oid.isin(ids[ids.duplicated(False)].index),'exclusion']+='|shared alias'
 q['matched']=q.exclusion.eq('')&q.bracketed.gt(0)
 write(q,'identity_resolution.csv');write(q[q.matched],'envelope_roster.csv')
 write(phot,'archival_photometry.csv.gz')
 v=pd.DataFrame(spec);write(v,'spectra_manifest.csv');write(measurements,'spectral_measurements.csv')
 ann=v[v.oid.isin(q[q.matched].oid)].copy()
 for k in ['H_retention','He_evidence','CSM','confidence','velocity_kms','velocity_error','adjudication']:ann[k]='unknown'
 write(ann,'envelope_annotations.csv')
 print('OSC',len(q),q.matched.sum(),q[q.matched].truth.value_counts(),flush=True)
 print(q[q.matched&(q.UV>0)&(q.NIR>0)].oid.tolist())
def prior():
 h=table(T/'roles.csv')
 targ=pd.read_csv(Q/'curator_key.csv').query("role=='target'").set_index('oid')
 held=set(targ.index)|set(h[h.parent.isin(cases)].index)
 logs=[]
 for oid in sorted(held):
  r=tax().loc[oid];logs.append(dict(oid=oid,parent=r.parent,registry=r.spectra,archive=r.wise,status='pending flux and two reviewers',reviewers=0,action='quarantine' if not r.eligible else 'retain benchmark only',change=False))
 write(logs,'adjudication_log.csv')
 a=pd.read_csv(P/'spectra.csv').query('verified')
 write(a[['oid','parent','file','archive','instrument','mjd','z','phase','truth','n_before','n_after','H_area','He_area','Si_area']],'prior_spectra.csv')
 h.loc[h.index.isin(held),'role']='diagnostic'
 assert not h[h.role.isin(['cal','cut','crossfit'])].shared_host.any()
 write(h.reset_index(),'roles.csv')
 x=h.loc[table(P/'ledger.csv').index]
 print(pd.crosstab(x.role,x.truth))
 write(h[h.branch=='Ibc_unspecified'].reset_index(),'unresolved.csv')
 z=table(N/'yse_screen.csv');z=z[z.included & z.cls.isin(['SN Ia','SN II','SN Ibc'])].copy()
 z=z[~z.host.duplicated(False)&~z.nonunique]
 # No ZTF development matches. Use only previously reported YSE histories for fixed template replay.
 z['truth']=z.cls.str[3:];assert not z.match_ztf.any()
 z['trigger']=table(N/'matched.csv').loc[z.index,'trigger']
 pts=[]
 with tarfile.open(R/'v10/inputs/yse_dr1_zenodo.tar.gz') as f:
  for item in f:
   o=Path(item.name).name.split('.')[0]
   if o not in z.index or not item.name.endswith('.snana.dat'):continue
   for s in f.extractfile(item).read().decode().splitlines():
    if s.startswith('OBS:'):
     _,t,b,_,v,e,*other=s.split()
     if float(e)>0 and b in 'grizXY' and int(other[-1],0)==0:pts.append(dict(parent=o,mjd=float(t),band=b,flux=float(v),sigma=float(e),flag=other[-1]))
 print('YSE',z.truth.value_counts(),len(pts))
 write(z.reset_index(),'yse.csv');write(pts,'yse_phot.csv.gz')
def forms():
 codes=[p.stem for p in sorted((O/'blind').glob('*.csv')) if p.stem[:1]!='_']
 for j in [1,2]:
  x=pd.DataFrame(dict(code=codes))
  for k in 'reviewer quality hydrogen helium silicon interaction line velocity velocity_error phase phase_error subtype alternative confidence reasons abstain'.split():x[k]=''
  x.to_csv(O/'blind'/('_review'+str(j)+'.csv'),index=False)
if __name__=='__main__':
 prior()
 if 'prior' not in sys.argv:archival();forms()

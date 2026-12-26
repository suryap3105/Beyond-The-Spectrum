"""Measure spectral windows after all classification outputs are immutable."""
from nplus_common import *
import gzip,io
from astropy.time import Time
from scipy.stats import spearmanr,rankdata,pearsonr,fisher_exact
from scipy.ndimage import gaussian_filter1d
from scipy.stats import false_discovery_control
from observe import observe
src=D/'sources'
def windows(w,f,z):
 ok=np.isfinite(w)&np.isfinite(f)&(w>0)
 w=w[ok]/(1+z);f=f[ok];j=w.argsort()
 w=w[j];f=f[j]
 ret={'samples':len(w),'rest_min':min(w),'rest_max':max(w)}
 # Smooth on a rest-frame wavelength grid. Reject large gaps, edges, unstable continua.
 for tag,line,left,right in [('Si',6355,5950,6280),('He',5876,5510,5820),('H',6563,6190,6500)]:
  use=(w>=left-90)&(w<=right+90)
  if sum(use)<10 or np.diff(w[use]).max()>55 or min(w[use])>left-35 or max(w[use])<right+35:continue
  grid=np.arange(left-70,right+71,2);s=gaussian_filter1d(np.interp(grid,w,f),8.)
  u=np.median(s[grid<left]);v=np.median(s[grid>right])
  if min(u,v)<=0 or max(u,v)>5*min(u,v):continue
  band=(grid>=left)&(grid<=right)
  g=grid[band];rel=1-s[band]/np.interp(g,[left-35,right+35],[u,v])
  k=np.argmax(rel)
  if not -.1<rel[k]<1.:continue
  ret[tag+'_area']=np.trapz(rel,g)
  ret[tag+'_depth']=rel[k]
  if k>7 and k<len(g)-8 and rel[k]>.08:
   ret[tag+'_vproxy']=299792.458*(line**2-g[k]**2)/(line**2+g[k]**2)
 return ret
def allspec():
 a=pd.read_csv(src/'sampling.csv',index_col=0)
 z=pd.read_csv(src/'snia_data.csv',index_col='ztfname')
 for o,row in a.iterrows():
  f=src/'dr2'/(row.basename+'.gz')
  if not f.exists():continue
  d=np.loadtxt(io.BytesIO(gzip.decompress(f.read_bytes())),usecols=(0,1))
  t=pd.to_datetime(str(row.date),format='%Y%m%d')
  meta=dict(archive='DR2',type_archive=z.at[o,'sn_type'],sub_archive=z.at[o,'sub_type'],archive_name=z.at[o,'iau_name'],
      instrument=row.telescope,mjd=Time(t.to_pydatetime()).mjd,z=z.at[o,'redshift'],phase=row.phase)
  yield o,f,meta,d[:,0],d[:,1]
 for f in sorted((src/'osc').glob('*.gz')):
  a=next(iter(json.loads(gzip.decompress(f.read_bytes())).values()))
  for s in a.get('spectra',[]):
   assert s['u_time']=='MJD' and s['u_wavelengths']=='Angstrom'
   o=f.name.split('.')[0]
   d=np.array([[float(t[0]),float(t[1])] for t in s['data']])
   red=s.get('redshift') or a.get('redshift',[{}])[0].get('value')
   if not red:continue
   meta=dict(archive='OSC',type_archive=a.get('claimedtype',[{}])[0].get('value'),archive_name=a['name'][2:].lower(),
      instrument=s.get('instrument'),mjd=float(s['time']),z=float(red),phase=np.nan)
   yield o,f,meta,d[:,0],d[:,1]
def side(d,prefix,ebv):
 a=d.copy()
 a[:,2:]/=10**(-.4*ebv*EXT[a[:,1].astype(int),None])
 f=shape(a) if len(d) else {}
 return {prefix+k:f.get(k,np.nan) for k in ['span','n','g_slope','r_slope','g_rise','r_rise','g_fade','r_fade']}
def corr(t):
 # One spectrum per parent. No simultaneous data in the pre-spectrum prefix.
 v=t.query("archive=='DR2' and truth=='Ia' and verified and abs(phase)<=15").drop_duplicates('oid')
 r=[]
 for k in ['Si_depth','Si_area','Si_vproxy','phase']:
  for l in ['pre_g_slope','pre_r_slope','pre_g_rise','pre_r_rise','post_g_slope','post_r_slope','pre_gr','post_gr','short_g_slope','short_r_slope']:
   u=v.dropna(subset=[k,l,'phase','z'])
   if len(u)<20 or u[l].nunique()<4:continue
   rho,p=spearmanr(u[k],u[l])
   z=[np.ones(len(u)),rankdata(u.z),u.instrument.eq('SEDm').astype(float)]
   if k!='phase':z.extend([rankdata(u.phase),rankdata(abs(u.phase))])
   Z=np.column_stack(z)
   def resid(x):
    y=rankdata(x)
    return y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]
   adj=pearsonr(resid(u[k]),resid(u[l])).statistic
   from scipy.stats import t as student
   df=len(u)-Z.shape[1]-1
   p2=2*student.sf(abs(adj)*np.sqrt(df/(1-adj**2)),df)
   r.append(dict(feature=k,photometry=l,n=len(u),rho=rho,p=p,adjusted=adj,partial_p=p2))
 a=pd.DataFrame(r)
 a['q']=false_discovery_control(a.partial_p)
 write(a,'spectral_associations.csv')
 print(a.sort_values('q').head(6).round(4).to_string(index=False))
def run():
 a=pd.read_csv(out/'ledger.csv',index_col='oid')
 hosts=pd.read_csv(out/'host_context.csv',index_col='oid',dtype={'galaxy':str})
 hist,full,*_=joblib.load(B/'observed.joblib')
 rows=[];obs=[]
 for o,f,r,w,fl in allspec():
  # Use entire UT date as an uncertainty window, even when fractional times supplied.
  t=r['mjd'];z=r['z'];d=full[o];dust=a.at[o,'MWEBV']
  lower=np.floor(t);upper=lower+1.
  pre=d[d[:,0]<lower];post=d[d[:,0]>=upper];short=hist[o][hist[o][:,0]<lower]
  edge=abs(t-a.at[o,'spec_obs'])
  same=str(r.get('archive_name')).lower().strip()==str(a.at[o,'parent']).lower()
  info=dict(oid=o,file=f.relative_to(D).as_posix(),**r,matching_name=same,
   verified=same and (r['archive']!='DR2' or a.at[o,'truth']=='Ia'),
   since_trigger=t-a.at[o,'trigger'],days_from_metadata=edge,
   rest_from_sampled_max=(t-d[np.argmax(d[:,2]),0])/(1+z),
   n_before=len(pre),n_after=len(post),same_date=len(d)-len(pre)-len(post),sparse_before=len(short),
   **windows(w,fl,z),**side(pre,'pre_',dust),**side(post,'post_',dust),**side(short,'short_',dust))
  for key,u in [('pre',pre),('post',post)]:
   if len(u) and np.any(u[:,2]>=3*u[:,3]):
    v=u.copy();v[:,2:]/=10**(-.4*dust*EXT[v[:,1].astype(int),None])
    info[key+'_gr']=observe(v,np.zeros(3))['first_gr']
  for mjd,band,flux,error in d:
   obs.append(dict(oid=o,spectrum=t,archive=r['archive'],mjd=mjd,band='gr'[int(band)],flux=flux,error=error,
     side='pre' if mjd<lower else 'post' if mjd>=upper else 'date_uncertain'))
  rows.append(info)
 u=pd.DataFrame(rows).join(a[['parent','subtype','truth','H_p_Ia','added','host','z_diff','target']],on='oid').join(
  hosts[['galaxy','confidence','mass','ssfr','site_gr']],on='oid')
 write(u,'spectra.csv')
 write(pd.DataFrame(obs).merge(u[['oid','mjd','archive','verified']].rename(columns={'mjd':'spectrum'}).drop_duplicates(),
     on=['oid','spectrum','archive'],validate='many_to_one'),'spectral_photometry.csv.gz')
 print('N',len(u),u.oid.nunique(),'before+after',u[(u.n_before>0)&(u.n_after>0)].oid.nunique(),
       'high',u[u.H_p_Ia>=.9].oid.nunique(),'mismatched',len(u[~u.matching_name]))
 print(u.groupby(['archive','truth']).oid.nunique())
 print(u[u.truth!='Ia'][['parent','subtype','archive','type_archive','matching_name','n_before','n_after','He_depth','H_depth','Si_depth']].to_string(index=False))
 corr(u)
 z=pd.read_csv(src/'snia_data.csv',index_col='ztfname')
 f=a.join(z[['sn_type','iau_name','sub_type','mwebv','redshift']].rename(columns={'mwebv':'dr2_ebv'}))
 f['spectrum_files']=u[u.verified].groupby('oid').size().reindex(f.index,fill_value=0)
 f['archive_day']=u[u.verified].groupby('oid').mjd.min()-f.trigger
 f['dr2_peculiar']=f.sn_type.eq('snia-pec')
 f['dr2_label_disagreement']=f.sn_type.notna()&f.truth.ne('Ia')
 f['mw_difference']=(f.dr2_ebv-f.MWEBV).abs()
 f['taken_by90']=f.archive_day.add(1).le(90)
 f['DR2_name_matches']=f.iau_name.str.lower()==f.parent.str.lower()
 f['unresolved_identity']=f.sn_type.notna()&~f.DR2_name_matches
 write(f.reset_index(),'event_evidence.csv')
 write(f[f.added&(f.truth!='Ibc')].reset_index(),'false41.csv')
 write(f[f.added&(f.truth=='Ibc')].reset_index(),'gains15.csv')
 x=f[f.DR2_name_matches&f.truth.eq('Ia')&~f.H_call]
 tab=pd.crosstab(x.added,x.dr2_peculiar)
 print('non-H Ia',tab,'odds, p',fisher_exact(tab))
 print(f[f.added].groupby('truth')[['spectrum_files','taken_by90','dr2_peculiar','DR2_name_matches']].sum())
 print('max dust difference',f.loc[f.added,'mw_difference'].max())
if __name__=='__main__':run()

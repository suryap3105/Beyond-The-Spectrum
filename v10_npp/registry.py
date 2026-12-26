from pathlib import Path
import numpy as np,pandas as pd,gzip,json,hashlib
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
D=Path(__file__).resolve().parent;R=D.parent;S=D/'sources';O=D/'results';O.mkdir(exist_ok=True)
P=R/'v10_nplus';N=R/'v10_n/results'
def table(p):return pd.read_csv(p,index_col=0,low_memory=False)
def norm(x):return x.fillna('').str.strip().str.replace(r'^(SN|AT)\s*','',regex=True).str.lower()
def tns():
 t=pd.concat([pd.DataFrame(json.load(gzip.open(p))) for p in (R/'v101_102c/sources/catalogues').glob('SN20*.gz')],ignore_index=True)
 t=t.rename(columns=lambda x:x.removeprefix('d:'))
 t['parent']=norm(t.fullname)
 t=t.drop_duplicates(['parent','type','ra','declination'])
 t=t[~t.parent.duplicated(False)].set_index('parent')
 return t
def bts():
 b=pd.read_csv(S/'public_bts.csv.gz')
 b['parent']=norm(b.IAUID)
 return b[~b.ZTFID.duplicated(False)].set_index('ZTFID')
def sky(x):
 r,d=np.deg2rad(x[['ra','dec']].astype(float).values.T)
 return np.c_[np.cos(r)*np.cos(d),np.sin(r)*np.cos(d),np.sin(d)]
def screen():
 t=tns();b=bts()
 x=b[b.type.str.startswith('SN I',na=False)&b.parent.str.match('20[12][0-9][a-z]+$')].copy()
 x=x[~x.parent.duplicated(False)]
 x['tns']=x.parent.map(t.type)
 c=SkyCoord(x.RA,x.Dec,unit=('hourangle','deg'));x['ra']=c.ra.deg;x['dec']=c.dec.deg
 x['sep']=np.linalg.norm(sky(x)-sky(t.reindex(x.parent).rename(columns={'declination':'dec'}).replace('nan',np.nan)),axis=1)*206265.
 x['ebv']=pd.to_numeric(x.A_V,errors='coerce')/3.1
 x=x[x.sep.le(3)&x.type.eq(x.tns)&x.ebv.between(0,1)&x.index.str.match('ZTF[12][0-9][a-z]{7}$')]
 # Remove previous identities and registered evaluation / control populations before opening a light curve.
 seen=set();pos=[]
 for p in ['v101s/results/joint_parents.csv','v10/inputs/identity_records.csv.gz','v101s/results/parents.csv','v101s/results/outside_screen.csv','v101_102r/results/roster.csv','v101/sources/v97.csv','v101/sources/bts_screen.csv']:
  q=pd.read_csv(R/p,low_memory=False)
  if p.endswith('bts_screen.csv'):q=q[q.protected|q.ambiguous|q.other_archive]
  for k in ('object_id','parent','oid'):
   if k in q:seen.update(q[k].dropna().astype(str).str.lower())
  if 'aliases' in q:seen.update(q.aliases.fillna('').str.lower().str.split('|').explode())
  if all(k in q for k in ['ra','dec']):pos.append(q[['ra','dec']].apply(pd.to_numeric,errors='coerce').dropna())
  keep=~x.index.str.lower().isin(seen)&~x.parent.isin(seen)
  print(p,keep.sum())
 near=cKDTree(sky(pd.concat(pos))).query(sky(x))[0]*206265.
 peer=cKDTree(sky(x)).query(sky(x),k=2)[0][:,1]*206265
 x=x[keep&(near>3)&(peer>3)]
 print('eligible',x.type.value_counts().to_dict(),x.parent.str[:4].value_counts().to_dict())
 x.index.name='oid';x.to_csv(S/'pool.csv')
if __name__=='__main__':screen()

from registry import *
from concurrent.futures import ThreadPoolExecutor
import re,time,requests
def index():
 files={}
 for p in [S/'history.json.gz',P/'sources/sne-2015-2019.json.gz']:
  data=json.load(gzip.open(p));repo='sne-2010-2014' if p.parent==S else 'sne-2015-2019'
  for f in data['tree']:
   if re.fullmatch('SN201[0-7][a-zA-Z]+.json(.gz)?',f['path']):
    files[f['path'].split('.')[0].lower()]=(repo,data['sha'],f['path'],f['size'])
 def val(k):return t.get(k,[{}])[0].get('value','')
 rows=[]
 for t in json.load(gzip.open(S/'astro.json.gz')):
  n=t['name'].lower()
  if n not in files or not t.get('claimedtype') or not val('ra') or not val('dec'):continue
  ty=val('claimedtype')
  if not ty.startswith('I') or '?' in ty:continue
  cnt=int(t.get('photolink','0').split(',')[0]);ns=int(t.get('spectralink','0').split(',')[0])
  bands=t.get('instruments','')
  if cnt<5 or ns<1 or not ('g' in bands and 'r' in bands):continue
  repo,sha,f,size=files[n]
  if size>10000000:continue
  rows.append(dict(oid=n,ra=val('ra'),dec=val('dec'),label=ty,host=val('host'),ebv=val('ebv'),
   aliases='|'.join(x['value'] for x in t.get('alias',[])),url='https://raw.githubusercontent.com/astrocatalogs/'+repo+'/'+sha+'/'+f))
 x=pd.DataFrame(rows)
 c=SkyCoord(x.ra,x.dec,unit=('hourangle','deg'));x.ra=c.ra.deg;x.dec=c.dec.deg
 old=pd.read_csv(R/'v10/inputs/identity_records.csv.gz',low_memory=False)
 ids=set()
 for k in ['object_id','aliases','parent']:ids.update(norm(old[k].fillna('').str.split('|').explode()).dropna())
 ids.discard('')
 a=pd.concat([old,table(R/'v101s/results/joint_parents.csv')])
 a=a[['ra','dec']].apply(pd.to_numeric,errors='coerce').dropna()
 near=cKDTree(sky(a)).query(sky(x))[0]*206265.
 alias=norm(x.aliases.str.split('|').explode()).isin(ids).groupby(level=0).any()
 x=x[(near>3)&~norm(x.oid).isin(ids)&~alias]
 x=x[~x.host.duplicated(False)|x.host.eq('')]
 x.to_csv(S/'osc.csv',index=False);print('Eligible',len(x),flush=True)
 return x
def fetch(r):
 p=S/'osc'/(r.oid+'.json.gz')
 if p.is_file():return True
 for i in range(2):
  try:
   a=requests.get(r.url,timeout=(12,45))
   if a.status_code==429:time.sleep(40);continue
   a.raise_for_status();b=gzip.decompress(a.content) if r.url.endswith('gz') else a.content
   j=next(iter(json.loads(b).values()))
   assert j['name'].lower()==r.oid
   p.write_bytes(gzip.compress(b,mtime=0));time.sleep(.55);return True
  except Exception as e:time.sleep(1)
 return False
if __name__=='__main__':
 (S/'osc').mkdir(exist_ok=True)
 x=index()
 with ThreadPoolExecutor(3) as ex:print('fetched',sum(ex.map(fetch,x.itertuples())))

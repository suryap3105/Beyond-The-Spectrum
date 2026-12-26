from pathlib import Path
import io,time,hashlib,requests,gzip
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
url='https://skyserver.sdss.org/dr14/SkyServerWS/SearchTools/SqlSearch'
Q={"stellar":("specid","SELECT specObjID AS id,lgm_tot_p50 AS mass,specsfr_tot_p50 AS ssfr,sfr_tot_p50 AS sfr FROM galSpecExtra WHERE specObjID IN ({})"),
"age":("specid","SELECT specObjID AS id,d4000_n AS dn,d4000_n_err AS dnerr FROM galSpecIndx WHERE specObjID IN ({})"),
"line":("specid","SELECT specObjID AS id,h_alpha_flux AS ha,h_alpha_flux_err AS hae,h_beta_flux AS hb,nIi_6584_flux AS nii,oIII_5007_flux AS oiii FROM galSpecLine WHERE specObjID IN ({})"),
"profile":("galaxy","SELECT objID AS id,bin,band,profMean,profErr FROM PhotoProfile WHERE band IN (1,2) AND objID IN ({})")}
def work(pair):
 key,q=pair
 p=D/'sources'/key/(hashlib.sha256(q.encode()).hexdigest()+'.csv.gz')
 if p.exists():return
 p.parent.mkdir(exist_ok=True,parents=True)
 for j in range(3):
  try:
   r=requests.get(url,params={'cmd':q,'format':'csv'},timeout=(18,85))
   if r.status_code==429:time.sleep(40);continue
   r.raise_for_status()
   a=pd.read_csv(io.BytesIO(r.content),comment='#',dtype=str)
   if 'id' not in a:raise ValueError(r.text[:150])
   p.write_bytes(gzip.compress(r.content,mtime=0));print(key,len(a),flush=True);time.sleep(1);return
  except Exception as e:
   print(key,str(e)[:100],flush=True)
   if '400 Client' in str(e) or 'ValueError' in str(type(e)):break
   time.sleep(3)
def batches():
 a=pd.read_csv(D.parent/'v10_n/results/hosts.csv',index_col=0,dtype={'galaxy':str})
 b=pd.read_csv(D.parent/'v102s/results/hosts.csv',index_col=0,dtype=str).loc[a[a.active].index]
 for k,(col,s) in Q.items():
  v=sorted(set(b[col].dropna()))
  assert all(i.isdigit() for i in v)
  n=58 if k=='profile' else 72
  yield [(k,s.format(','.join(v[i:i+n]))) for i in range(0,len(v),n)]
if __name__=='__main__':
 with ThreadPoolExecutor(3) as ex:
  sets=list(batches());list(ex.map(work,[s[0] for s in sets]))
  for s in sets:
   if any((D/'sources'/s[0][0]).glob('*.csv.gz')):list(ex.map(work,s))

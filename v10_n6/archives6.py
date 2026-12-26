from acquire6 import *
import json,hashlib
from concurrent.futures import ThreadPoolExecutor
def attempt(pair):
 try:return get(*pair)
 except Exception as e:print(pair[0],str(e)[:220],flush=True)
def filters():
 a=[('sdss_'+k+'.xml','https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=SLOAN/SDSS.'+k) for k in 'gri']
 a+=[('des_'+k+'.xml','https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=CTIO/DECam.'+k) for k in 'gri']
 a+=[('index.html',url),('des.json','https://zenodo.org/api/records/14332953')]
 with ThreadPoolExecutor(3) as ex:list(ex.map(attempt,a))
if __name__=='__main__':
 filters()
 if (S/'des.json').exists():
  fs=json.loads((S/'des.json').read_bytes())['files']
  print([(f['key'],f['size']) for f in fs],flush=True)
  for f in sorted(fs,key=lambda f:f['size']):
   k=f['key']
   if not k.startswith('DES-SN5YR_DIFFIMG_') or not k.endswith('.FITS.gz') or f['size']>800000000 or Path(k).name!=k:continue
   p=attempt((k,'https://zenodo.org/records/14332953/files/'+k+'?download=1'))
   if p:
    with p.open('rb') as src:assert 'md5:'+hashlib.file_digest(src,'md5').hexdigest()==f['checksum']

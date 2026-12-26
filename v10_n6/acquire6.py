from pathlib import Path
import requests,re,sys
from urllib.parse import urljoin
S=Path(__file__).resolve().parent/'sources'
S.mkdir(exist_ok=True)
url='https://data.sdss.org/sas/dr10/boss/papers/supernova/'
def get(k,u):
 p=S/k
 if not p.exists():
  r=requests.get(u,timeout=(15,150),stream=True)
  r.raise_for_status()
  print(k,r.headers.get('Content-Length'),flush=True)
  with p.with_suffix(p.suffix+'.tmp').open('wb') as f:
   for block in r.iter_content(1024*1024):f.write(block)
  Path(f.name).rename(p)
 return p
if __name__=='__main__':
 s=get('index.html',url).read_text()
 links=re.findall('href="([^"]+)"',s,re.I);print(links,flush=True)
 for f in sys.argv[1:]:
  if f in 'gri':
   get('sdss_'+f+'.xml','https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=SLOAN/SDSS.'+f)
  else:
   assert f in links
   get(Path(f).name,urljoin(url,f))

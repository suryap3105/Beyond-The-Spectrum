from acquire import get,S,requests,json,gzip
import re,hashlib
r=get('sedmeta.json.gz','https://zenodo.org/api/records/17955092')
a=json.loads(gzip.decompress(r))
print(a['metadata']['title'],str(a['metadata']['description'])[:750])
for p in a['files']:
 f=p['key'];print(f,p['size'],flush=True)
 if not re.fullmatch(r'[a-zA-Z0-9_.-]+',f) or p['size']>180000000:continue
 out=S/('sed_'+f)
 if not out.exists():
  v=requests.get('https://zenodo.org/records/17955092/files/'+f+'?download=1',timeout=(15,100))
  v.raise_for_status();assert 'md5:'+hashlib.md5(v.content).hexdigest()==p['checksum'];out.write_bytes(v.content)

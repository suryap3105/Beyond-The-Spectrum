from acquire import S,requests
import tarfile,time,sys
for suffix in ('','_extended'):
 fn='yadavalli_zenodo_2025'+suffix+'.tar.gz'
 p=S/('sedona'+suffix+'.part')
 # Sequentially cache up to 256 MiB of each public archive. Never execute or unpack code.
 if not p.exists():
  with requests.get('https://zenodo.org/records/17955092/files/'+fn+'?download=1',stream=True,headers={'Range':'bytes=0-268435455'},timeout=(20,120)) as r:
   print(fn,r.status_code,r.headers.get('Content-Range'),flush=True)
   if not r.ok:continue
   with p.open('wb') as f:
    for i,chunk in enumerate(r.iter_content(chunk_size=1024*1024)):
     f.write(chunk)
     if i%32==0:print(i,flush=True)
     if i>=255:break
 with tarfile.open(p,'r|gz') as f:
  for i,t in enumerate(f):
   print(t.name,t.size)
   if i>=12:break

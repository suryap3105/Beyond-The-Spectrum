"""Require all three publication PDFs to reproduce pixel for pixel after extraction."""
import sys,subprocess,json,hashlib
from pathlib import Path
qa=json.load(open('PDF_CHECK.json'))
report={}
for key in ['Ranking.pdf','Supplement.pdf','astronomy_computing/Astronomy_Computing.pdf']:
 def render(path):
  p=subprocess.Popen([sys.argv[1],'-r','152',str(path)],stdout=subprocess.PIPE)
  results=[]
  for _ in qa[key]['pages']:
   assert p.stdout.readline().strip()==b'P6'
   w,h=map(int,p.stdout.readline().split())
   assert p.stdout.readline().strip()==b'255'
   b=p.stdout.read(w*h*3)
   assert len(b)==w*h*3
   results.append(hashlib.sha256(b).hexdigest())
  assert not p.stdout.read(1) and p.wait()==0
  return results
 a=render(key)
 b=render(Path('.tmp/format-check/release')/key)
 assert a==b,key
 report[key]=a
 print(key,len(a),'pages pixel identical at 152 dpi',flush=True)
Path('REBUILD_CHECK.json').write_text(json.dumps(report,indent=1))

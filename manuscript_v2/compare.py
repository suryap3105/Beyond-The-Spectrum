"""Pixel comparison of a clean rebuild of both TeX documents."""
from pathlib import Path
from subprocess import run
from hashlib import sha256
import json,sys
from PIL import Image
report={}
for name in ['Ranking','Supplement']:
 key=name+'.pdf'
 for prefix,target in [('.','primary'),('.tmp/format-check/release','copy')]:
  run([sys.argv[1],'-r','152','-png',str(Path(prefix)/key),'.tmp/format-check/'+target+name],check=True)
 a=sorted(Path('.tmp/format-check').glob('primary'+name+'-*.png'));b=sorted(Path('.tmp/format-check').glob('copy'+name+'-*.png'))
 assert len(a)==len(b)==len(json.load(open('PDF_CHECK.json'))[key]['pages'])
 hashes=[]
 for x,y in zip(a,b):
  def pixels(f):
   with Image.open(f)as im:return sha256(im.convert('RGB').tobytes()).hexdigest()
  hx=pixels(x);assert hx==pixels(y),x
  hashes.append(hx)
 print(key,len(hashes),'pages, pixel-identical at 152 dpi')
 report[key]=hashes
Path('REBUILD_CHECK.json').write_text(json.dumps(report,indent=1))

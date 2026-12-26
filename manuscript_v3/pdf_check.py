"""Run with pypdf. Records visible content, font embedding and annotation checks."""
from pathlib import Path
from pypdf import PdfReader
import json,hashlib,sys,re
def inspect(fname):
 d=PdfReader(fname); seen=set(); fonts={};bad=[];links=[];pages=[];images=[];boxes=[]
 def resources(obj):
  dic=obj.get_object()
  for ref in dic.get('/Font',{}).get_object().values() if '/Font'in dic else []:
   o=ref.get_object()
   if '/DescendantFonts'in o:o=o['/DescendantFonts'][0].get_object()
   ds=o.get('/FontDescriptor',{})
   if ds:ds=ds.get_object()
   name=str(o.get('/BaseFont','?'))
   typ=str(o['/Subtype'])
   embedded=any(k.startswith('/FontFile') for k in ds)
   if not embedded or typ=='/Type3':bad.append(name)
   fonts[name]=[typ,embedded]
  for ref in dic.get('/XObject',{}).get_object().values() if '/XObject'in dic else []:
   if ref.idnum in seen:continue
   seen.add(ref.idnum);obj=ref.get_object()
   if '/Resources'in obj:resources(obj['/Resources'])
   if obj.get('/Subtype')=='/Image':images.append((obj['/Width'],obj['/Height']))
 for n,page in enumerate(d.pages,1):
  geom=[float(x) for x in page.mediabox]
  boxes.append(geom)
  assert tuple(page.cropbox)==tuple(page.mediabox) and not page.rotation
  if fname=='Ranking.pdf':
   assert max(abs(x-y) for x,y in zip(geom,[0,0,576,782.929]))<.01,(fname,n,geom)
  resources(page['/Resources'])
  for a in page.get('/Annots',[]):
   o=a.get_object()
   if o.get('/Subtype')=='/Link'and o.get('/Border',[0,0,1])[2]!=0 and o.get('/BS',{}).get('/W',1)!=0:links.append(n)
  s=page.extract_text()
  pages.append([n,len(s),hashlib.sha256(s.encode('utf8')).hexdigest()])
  if '--preview'in sys.argv:
   print(n,' '.join(s.split())[:39],'...',' '.join(s.split())[-41:])
  Path('.tmp/'+Path(fname).stem+'-'+str(n)+'.txt').write_text(s,encoding='utf8')
 print(fname,len(pages),'pages',len(fonts),'fonts',len(images),'images','font problems',bad,'bordered links',links)
 assert not bad and not links
 if 'figures' in fname:assert not images
 assert len({tuple(x) for x in boxes})==1, (fname,boxes)
 return dict(pages=pages,fonts=fonts,images=images,bordered_links=links,media_boxes_pt=boxes)
if __name__=='__main__':
 d={n:inspect(n) for n in ['Ranking.pdf','Supplement.pdf','astronomy_computing/Astronomy_Computing.pdf']+sorted(str(q) for q in Path('figures').glob('*.pdf'))}
 Path('PDF_CHECK.json').write_text(json.dumps(d,indent=1))

from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,re
def sources():
 files=[p for p in Path('.').iterdir() if p.suffix in ('.bst','.sty','.cls','.tfm','.pfb','.fd','.map','.png','.tex') and p.name!='check.tex']
 return sorted(files+list(Path('figures').glob('*.pdf')))
def zipit(n,items):
 with ZipFile(n,'w',compression=ZIP_DEFLATED,compresslevel=9)as z:
  for f in items:z.write(f,Path(f).as_posix())
def main():
 with ZipFile('template/official.zip')as z:
  for p in sources():
   if p.suffix not in ('.tex','.pdf'):assert p.read_bytes()==z.read('ACCESS_latex_template_20260513/'+p.name),p
 zipit('IEEE_Access_source.zip',sources()+[Path('BUILD.md')])
 with ZipFile('IEEE_Access_source.zip')as z:
  assert z.testzip()is None
  z.extractall('.tmp/format-check/release')
 print('exact template assets and class files verified;',len(sources()),'files and build instructions')
if __name__=='__main__':main()

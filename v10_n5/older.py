from acquire import *
from pathlib import Path
import csv
R=S.parents[1]
seen=set()
for p in [R/'v10/inputs/identity_records.csv.gz',R/'v101_102l/templates.csv',R/'v101_102j/registry.csv']:
 with (gzip.open(p,'rt',encoding='utf8') if p.suffix=='.gz' else p.open(encoding='utf8')) as f:
  for row in csv.DictReader(f):
   for c in ('name','parent','object_id','aliases','oid'):
    seen.update(re.sub('^(SN|AT) *','',x.strip()).lower() for x in re.split('[|,]',row.get(c,'')))
keep=[]
for repo in ['sne-2005-2009','sne-2000-2004']:
 b=get(repo+'.json.gz','https://api.github.com/repos/astrocatalogs/'+repo+'/git/trees/master?recursive=1')
 if not b:continue
 q=json.loads(gzip.decompress(b))
 v=[(a['size'],a['path']) for a in q['tree'] if re.fullmatch(r'SN200[0-9][A-Za-z]+\.json(\.gz)?',a['path']) and a['path'].split('.')[0][2:].lower() not in seen and a['size']>200000]
 for sz,name in sorted(v,reverse=True)[:60]:keep.append(repo+'/'+q['sha']+'/'+name)
print(len(keep))
(S/'older.txt').write_text('\n'.join(keep))
with ThreadPoolExecutor(3) as pool:print(sum(pool.map(fetch,keep)))

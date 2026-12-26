"""Select public catalogue names only, before reading any spectral flux."""
import gzip,json,csv,re
from pathlib import Path
S=Path(__file__).resolve().parent/'sources'
R=S.parents[1]
def key(x):return re.sub('^(SN|AT) *','',x.strip()).lower()
seen=set()
for p in [R/'v10/inputs/identity_records.csv.gz',R/'v101_102l/templates.csv',R/'v101s/results/joint_parents.csv',R/'v101_102j/registry.csv',R/'v10_n4/results/roster.csv',R/'v10_nppp/results/sensitivity/panel.csv']:
 with (gzip.open(p,'rt',encoding='utf8') if p.suffix=='.gz' else p.open(encoding='utf8')) as f:
  for row in csv.DictReader(f):
   for c in ('name','parent','object_id','aliases','oid'):
    seen.update(map(key,re.split('[|,]',row.get(c,''))))
keep=[]
for p in [S/'sne-2010-2014.json.gz',R/'v10_nplus/sources/sne-2015-2019.json.gz']:
 q=json.load(gzip.open(p))
 v=[(a['size'],a['path']) for a in q['tree'] if re.fullmatch(r'SN201[0-7][A-Za-z]+\.json(\.gz)?',a['path']) and key(a['path'].split('.')[0]) not in seen and a['size']>120000]
 print(len(v),sorted(v,reverse=True)[:4])
 for sz,name in sorted(v,reverse=True)[:95]:keep.append(p.name.split('.')[0]+'/'+q['sha']+'/'+name)
print(len(keep))
(S/'requests.txt').write_text('\n'.join(keep))

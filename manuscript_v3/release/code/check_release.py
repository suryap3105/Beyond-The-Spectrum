from pathlib import Path as P
import json,csv,hashlib
assert __debug__
def h(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def table(p):return list(csv.DictReader(open(p,newline='')))
for l in P('SHA256SUMS.txt').read_text().splitlines():
 d,p=l.split('  ',1)
 assert h(p)==d,p
mapping={'chronological':('host_dev/confirmation/lock','queues'),'host_exploratory':('host_dev/host_exploration/lock','queues')}
for n in ('C2','P0prime','published'):mapping['withheld_'+n]=('g7_round/release/queues',n)
for key,n in [('training',893),('confirmation',2029),('withheld',956)]:
 a=table(key+'_ids.csv')
 assert len(a)==len(set(v['idx'] for v in a))==n
for k,(path,name) in mapping.items():
 f='queues/'+k+'.csv'
 assert h(f)==json.loads((P('source_snapshot')/path/'receipt.json').read_bytes())['files'][name+'.csv']
 ids=table('withheld_ids.csv' if k.startswith('withheld') else 'confirmation_ids.csv')
 for v in table(f):
  m=ids[int(v['idx'])]
  assert m['idx']==v['idx']
  if 'oid'in v:assert m['oid']==v['oid']
  if 'year'in v:assert m['year']==v['year']
 print(f,len(table(f)),'rows match frozen receipt and identifiers')
print('Release file integrity verified.')

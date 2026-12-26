"""One-time capture. No reads outside the named project releases."""
from base7 import *
r=D.parent
v=r/'observation_aware_v06'
need(sha(v/'manifest.json')==OLD,'prior')
files={}
for folder,keys in [(v,[*read(v/'manifest.json'),'manifest.json','RELEASE.sha256']),
    (r/'observation_aware_v05',['origins/jev41.csv','origins/stamp_candidates.csv','origins/other_series.csv','public/jev3pi.gz','manifest.json','stats5.py','PLAN.md','statistics/ranks.csv']),
    (r/'v10_n8_qualification_102',[*read(r/'v10_n8_qualification_102/manifest.json'),'manifest.json','RELEASE.sha256'])]:
    for k in keys:files[folder.name+'/'+k]=(folder/k).read_bytes()
for a in read(v/'identity/v06_census.json'):
    for s in a['source_records']:
        b=(r/s['path']).read_bytes()
        need(h(b)==s['sha256'],'prior input')
        files[s['path']]=b
archive(I/'frozen.zip',files)
print(len(files),sha(I/'frozen.zip'))

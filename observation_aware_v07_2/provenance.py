"""Describe the local observations and archive gaps without contacting any archive."""
from common import *
from acquire import plan
from comparison_images import urls
def register(out):
    entries=[]
    def add(item,where,kind,status='RETAINED',note=''):
        p=SRC/item if item else None
        if p:need(p.is_file(),item)
        entries.append(dict(record=kind,archive=where,path=item,status=status,sha256=sha(p) if p else None,note=note))
    for n in TARGETS:
        add('field_'+n+'.json',(SRC/('query_'+n+'.txt')).read_text().strip(),'CATCH','RETAINED','Fixed-coordinate result, all ATLAS sites')
    for p in sorted(SRC.glob('*.pdf')):
        add(p.name,'https://pdssbn.astro.umd.edu/holdings/pds4-gbo.ast.atlas.survey-v1.0/document/'+p.name,'ATLAS documentation')
    add('catch_api.json','https://catch.astro.umd.edu/apis','CATCH API description',note='Service documentation page')
    add('lris.csv',(SRC/'lris.csv.url').read_text().strip(),'Keck LRIS TAP')
    add('goodman.json',load(SRC/'goodman.json')['query'],'LCO frames',note='Selected public metadata fields only')
    add('goodman_header.json',load(SRC/'goodman_header.json')['url'],'LCO headers',note='Selected public metadata fields only')
    for t,u in plan():
        item='stamps/'+t+'.diff'
        if t=='01a59489o0308o':u=u.replace('0.070deg','0.16deg')
        if (SRC/item).exists():add(item,u,'PDS difference')
        elif (SRC/'stamps'/(t+'.fits')).exists():
            add('',u,'PDS difference','HTTP_404',t)
            add('stamps/'+t+'.fits',u.replace('.diff?','.fits?').replace('0.070deg','0.04deg'),'PDS science','HEADER_ONLY',t)
        else:
            need(t.startswith('02a59478o'),'undocumented gap '+t)
            add('',u,'PDS difference','HTTP_500',t)
    for t,u in urls(out):
        item=next((str(k)+'/'+t+'.fits' for k in ('stamps','comparisons') if (SRC/k/(t+'.fits')).exists()),None)
        if item:add(item,u,'PDS science')
        else:
            need(t.startswith('02a59478o'),'undocumented comparison gap '+t)
            add('',u,'PDS science','HTTP_500',t)
    retained=[r['path'] for r in entries if r['path']]
    need(len(set(retained))==len(retained),'duplicate source')
    need(set(retained)=={p.relative_to(SRC).as_posix() for p in SRC.rglob('*') if p.is_file() and p.suffix not in ('.url','.txt')},'unregistered input')
    table(out/'archive_ledger.csv',entries)

from evidence.common import *
from recruitment.ledger import deduplicate

def build_verified_components(nodes,edges):
    links={n:n for n in nodes}
    def find(n):
        while n!=links[n]:
            links[n]=links[links[n]]
            n=links[n]
        return n
    unresolved=[]
    for e in edges:
        if e['status']=='VERIFIED':
            need(e['evidence_id'] and e['evidence_locator'],'unbacked edge')
            if e['edge_type'] in config('dependency_rules')['connect']:
                a,b=map(find,(e['source_node'],e['target_node']))
                links[max(a,b)]=min(a,b)
        elif e['status'] in ['SUSPECTED','UNKNOWN']:unresolved.append(e)
        else:need(e['status']=='DISPROVED','unrecognized relation')
    groups=defaultdict(list)
    for n in sorted(links):groups[find(n)].append(n)
    return [v for v in groups.values() if len(v)>1],unresolved

def graph(out,data):
    p=out/'dependence'
    edges=[]
    def add(a,b,kind,status,loc,reason):
        edges.append(dict(edge_id=digest(encode([a,b,kind,loc])),source_node=a,target_node=b,edge_type=kind,status=status,
             evidence_id=digest(loc),evidence_locator=loc,reason=reason,reviewer='automated screen',reviewed_at_utc=STAMP))
    names=defaultdict(list)
    for r in data:
        cid=r['candidate_id'];names[parent(r['official_name'])].append(cid)
        add(cid,'SURVEY:'+r['classification_sources'],'SOURCE_RECORD','VERIFIED',r['evidence_locator'],'catalogue provenance only')
        for k in config('dependency_rules')['required']:
            add(cid,None,k.upper(),'UNKNOWN',r['evidence_locator'],'incomplete evidence')
    for r in deduplicate(data):
        add(r['left'],r['right'],'SAME_EVENT_ALIAS','SUSPECTED',r['first']+' / '+r['second'],r['basis'])
    for file,field1,field2 in [(O/'host_pairs.csv','event1','event2'),(T/'host_collisions.csv','first','second')]:
        for i,r in enumerate(rows(file),2):
            a,b=parent(r[field1]),parent(r[field2])
            if a==b:continue
            for u in names.get(a,['EXTERNAL:'+a]):
                for v in names.get(b,['EXTERNAL:'+b]):
                    add(u,v,'SAME_HOST_ENVIRONMENT','SUSPECTED',source(file)+'#'+str(i),'host screen only')
    for i,r in enumerate(rows(V/'dependence/legacy_pairs.csv'),2):
        add(r['a'],r['b'],'LEGACY_'+r['kind'].upper(),'SUSPECTED',source(V/'dependence/legacy_pairs.csv')+'#'+str(i),'previous review')
    for i,r in enumerate(rows(out/'photometry/comparisons.csv'),2):
        if r['source_b_measurement_id']:
            add(r['source_a_measurement_id'],r['source_b_measurement_id'],'SAME_PUBLISHED_MEASUREMENT','SUSPECTED',
                'photometry/comparisons.csv#'+str(i),'timing or bin only')
    for j in rows(A/'queue.csv'):
        for cid in names[parent(j['name'])]:
            add(cid,'PARENT:'+parent(j['name']),'ATLAS_TARGET','VERIFIED',source(A/'queue.csv')+'#'+j['task'],'requested position')
    components,unknown=build_verified_components([r['candidate_id'] for r in data],edges)
    lookup={n:digest(encode(v)) for v in components for n in v}
    for status in ('VERIFIED','UNKNOWN','SUSPECTED','DISPROVED'):
        table(p/(status.lower()+'_edges.csv'),[r for r in edges if r['status']==status],list(edges[0]))
    table(p/'components.csv',(dict(parent_id=r['candidate_id'],component=lookup.get(r['candidate_id']),
        independent='UNKNOWN',complete=False) for r in data))
    graph_hash=digest(encode([listing(p),listing(out/'hosts'),sha(out/'atlas_lineage/provenance_edge.csv'),
                               sha(out/'photometry/comparisons.csv'),config('dependency_rules')]))
    save(p/'dependency_report.json',dict(graph_hash=graph_hash,confirmed_multi_record_components=len(components),
        certified_independent_components=None,unresolved_relationships=len(unknown),counts=Counter(r['status'] for r in edges),
        complete=False,reason='Unverified identities, host links, references, calibrations and survey sampling.'))
    return graph_hash

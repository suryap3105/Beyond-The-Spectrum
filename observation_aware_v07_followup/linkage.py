"""Conservative collision screens. Edges are hypotheses only."""
from collections import Counter, defaultdict
import json
import math
import re
from scipy.spatial import cKDTree
from common import V, ROOT, PRIOR, TARGETS, rows, require, write, dump

POS = {'SN Ib':'Ib', 'SN Ic':'Ic', 'SN Ibn':'Ibn', 'SN Ic-BL':'Ic_BL', 'SN Ib/c':'Ibc_unspecified'}
MISS = {'','na','nan','null','unknown','none','unresolved','notavailable','unverified','-','0'}


def canon(s):
    k = re.sub(r'[^a-z0-9+-]', '', s.casefold())
    k = re.sub(r'^(sn|at)(?=[12]\d{3}[a-z])', '', k)
    return '' if k in MISS else k


def host(s):
    k = canon(s.removesuffix(' (NED)'))
    return re.sub(r'^(ngc|ugc|pgc|ic)0+(\d+)$', r'\1\2', k)


def xyz(ra, dec):
    try:
        a,b = float(ra),float(dec)
    except (ValueError, TypeError):
        return None
    if not (0 <= a < 360 and -90 <= b <= 90):
        return None
    a,b = math.radians(a),math.radians(b)
    return math.cos(a)*math.cos(b),math.sin(a)*math.cos(b),math.sin(b)


def sep(a,b):
    if a is None or b is None:
        return None
    return round(7200*math.degrees(math.asin(min(1,math.dist(a,b)/2))), 6)


def connect(entries, radius):
    """Yield components and every direct witness. Distant aliases stay flagged."""
    parents = list(range(len(entries)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(i,j):
        a,b = find(i),find(j)
        parents[max(a,b)] = min(a,b)
    edges = defaultdict(set)
    seen = defaultdict(list)
    points = []
    for i, r in enumerate(entries):
        for k in sorted(set(r['keys'])-{''}):
            for j in seen[k]:
                edges[j,i].add(k)
                union(i,j)
            seen[k].append(i)
        if r['pos'] is not None:
            points.append(i)
    if points:
        tree = cKDTree([entries[i]['pos'] for i in points])
        for a,b in tree.query_pairs(2*math.sin(math.radians(radius/3600)/2)):
            i,j = points[a],points[b]
            edges[i,j].add('sky')
            union(i,j)
    return [find(i) for i in range(len(entries))], edges


def host_screen(out,cat,yse):
    records = []
    def add(n, source, h, ra='', dec=''):
        records.append(dict(name=n, source=source, original=h, keys={host(h)}, pos=xyz(ra,dec)))
    positions = {}
    for n,r in cat.items():
        add(n,'Sherlock',r['Sherlock Catalogue ID(s)'],r['Sherlock Host RA (degrees)'],r['Sherlock Host Dec (degrees)'])
        positions[n] = records[-1]['pos']
    for r in rows(V/'hosts/evidence.csv'):
        add(r['parent'],r['source'],r['candidate'],r['host_ra'],r['host_dec'])
    for r in yse:
        if host(r['host']):
            add(r['name'],'YSE name',r['host'])
    _,edges = connect(records,5)
    pairs = []
    collisions = defaultdict(set)
    for (i,j),basis in sorted(edges.items()):
        a,b = records[i],records[j]
        if a['source'] != 'Sherlock':
            continue
        same = canon(a['name']) == canon(b['name'])
        if not same:
            collisions[a['name']].add(b['name'])
            if b['source']=='Sherlock':
                collisions[b['name']].add(a['name'])
        pairs.append(dict(event1=a['name'],host1=a['original'],event2=b['name'],host2=b['original'],
                          source2=b['source'],reason='|'.join(sorted(basis)),same_event_name=same,
                          centers_arcsec=sep(a['pos'],b['pos']),verified=False))
    write(out/'host_pairs.csv', pairs)
    return positions,collisions


def build(out,cat,curves,extra):
    entries = []
    def add(source, name, ra='', dec='', aliases='', prior=False, pid='', subtype='', label='', keys=()):
        entries.append(dict(source=source, name=name, pos=xyz(ra,dec), pid=pid, prior=prior,
                            subtype=subtype, label=label, keys={canon(name),*(canon(x) for x in aliases.split('|')),*keys}))
    for n,r in cat.items():
        add('ATLAS100', n, r['RA (degrees)'], r['Dec (degrees)'], r['ATLAS Name']+'|'+r['TNS Discovery Name']+'|'+extra.get(n,''),
            label=r['Spectral Type'],subtype=POS.get(r['Spectral Type'],''))
        require(entries[-1]['pos'] is not None, n)
    for path in PRIOR:
        version = path.split('/')[0][-2:]
        for r in rows(ROOT.parent/path):
            if version == '06':
                add('v06',r['source_name'],r['ra'],r['dec'],r['aliases'],r['prior_match']!='False',
                    r['parent_id'],r['subtype'],r['historical_classification'],['pid:'+r['parent_id']])
            else:
                add('v'+version,r.get('oid',r.get('parent')),r['ra'],r['dec'],r.get('aliases',''),True)
    yse = rows(V/'recruitment/yse.csv')
    for r in yse:
        add('YSE',r['name'],r['ra'],r['dec'],label=r['spec_class'])
    for r in rows(V/'recruitment/targeted_osc.csv'):
        add('OSC',r['name'],aliases=r['aliases'],label=r['literal_type'])
    for r in rows(V/'inputs/extra_sources.csv'):
        add('TNS',r['name'],aliases=r['alias'],label=r['source_type'])
    for r in rows(V/'recruitment/crosswalk.csv'):
        add('crosswalk',r['name'],prior=r['prior_use']=='True',keys=['v07:'+r['group']])
    leads = {r['parent_id']:r for r in rows(V/'recruitment/leads.csv')}
    require(len(leads)==697 and all(r['eligible']=='False' for r in leads.values()),'lead inventory')
    for p,r in leads.items():
        add('leads',r['name'],prior=r['prior_collision']=='True',pid=p,subtype=r['subtype'],label=r['original'],
            keys=['pid:'+p,'v07:'+r['group']])
    kit = rows(V/'inputs/kit/candidate_manifest.csv')
    for r in kit:
        add('kit',r['target'].split()[1],r['ra_deg_j2000'],r['dec_deg_j2000'],r['aliases'].replace(';','|'))
    g, edges = connect(entries,10)
    pools = defaultdict(list)
    for i,r in enumerate(entries):
        pools[g[i]].append(r)
    links = []
    for (i,j),basis in sorted(edges.items()):
        if i >= len(cat):
            continue
        a,b = entries[i],entries[j]
        links.append(dict(name=a['name'],source=b['source'],candidate=b['name'],pid=b['pid'],
                          label=b['label'],basis='|'.join(sorted(basis)),sep_arcsec=sep(a['pos'],b['pos']),
                          prior=b['prior'],identity_verified=False))
    write(out/'event_edges.csv',links)
    positions,collisions = host_screen(out,cat,yse)
    catalog, queue = [], []
    for i,(n,r) in enumerate(cat.items()):
        pool = pools[g[i]]
        pids = sorted({x['pid'] for x in pool if x['pid']})
        known = sorted(set(pids)&set(leads))
        other = {x['source'] for x in pool} - {'ATLAS100'}
        prior = any(x['prior'] for x in pool)
        peer = sorted(x['name'] for x in pool if x['source']=='ATLAS100' and x['name']!=n)
        original = {x['subtype'] for x in pool if x['source']=='v06' and x['subtype'] in POS.values()}
        subtype = entries[i]['subtype']
        suspect = len(pids)>1 or bool(peer)
        status = ('prior_hold' if prior else 'multiple_hold' if suspect else 'existing_lead' if known
                  else 'other_overlap' if other else 'no_overlap_found')
        prod = curves[n]
        item = dict(name=n, atlas=r['ATLAS Name'], discovery_name=r['TNS Discovery Name'],
                    label=r['Spectral Type'], label_source=r['Spectral Type Source'], positive_hint=subtype,
                    screen=status, sources='|'.join(sorted(other)), prior_hold=prior, other_atlas='|'.join(peer),
                    parent_candidates='|'.join(pids), leads='|'.join(known), previous_positive_hints='|'.join(sorted(original)),
                    positive_disagreement=bool(subtype and original-{subtype}),
                    host=r['Sherlock Catalogue ID(s)'], host_offset_arcsec=sep(entries[i]['pos'],positions[n]),
                    reported_arcsec=r['Sherlock Separation (arcsec)'], host_z=r['Sherlock Host z'],
                    possible_shared_host='|'.join(sorted(collisions[n])), series=len(prod),
                    daily_rows=sum(x['corrected_rows'] for x in prod), unmasked=sum(x['mask0_usable'] for x in prod),
                    high_sn=sum(x['sn5_mask0'] for x in prod), variant_review=any(x['original_only'] or x['corrected_only']
                        or x['changed_context'] or x['nonconstant_delta'] or x['comments_both'] for x in prod),
                    independent_component='', identity_verified=False, host_verified=False, independently_reviewed=False, eligible=False)
        catalog.append(item)
        if subtype == 'Ib':
            queue.append(dict(**item, source_url='https://www.wis-tns.org/object/'+n))
    queue.sort(key=lambda r:(r['screen']!='no_overlap_found',r['prior_hold'],bool(r['possible_shared_host']),
                             r['variant_review'],r['label_source']!='1',r['name']))
    write(out/'catalog_audit.csv',catalog)
    write(out/'ordinary_ib.csv',queue)
    requests = []
    for r in kit:
        n = r['target'].split()[1]
        hits = [a for a in links if a['source']=='kit' and a['candidate']==n]
        requests.append(dict(name=n,ra=r['ra_deg_j2000'],dec=r['dec_deg_j2000'],mjd_min=57000,
                             atlas100_matches='|'.join(a['name'] for a in hits),
                             sep_arcsec='|'.join(str(a['sep_arcsec']) for a in hits),request='FP difference',
                             submitted=False,raw_exposures_acquired=False))
    require({r['name'] for r in requests} == set(TARGETS), 'queue')
    write(out/'forced_requests.csv',requests)
    requirements = json.loads((V/'recruitment/requirements.json').read_bytes())
    dump(out/'screen.json',dict(records=len(catalog),status=Counter(r['screen'] for r in catalog),
        ib=Counter(r['screen'] for r in queue),ib_source=Counter(r['label_source'] for r in queue),
        fresh_by_label=Counter(r['label'] for r in catalog if r['screen']=='no_overlap_found'),
        positive_disagreements=sum(r['positive_disagreement'] for r in catalog),
        possible_host_collision_events=sum(bool(r['possible_shared_host']) for r in catalog),
        missing_host_coordinates=sum(v is None for v in positions.values()),
        linked_leads=len({p for r in catalog for p in r['leads'].split('|') if p}),
        minimum=requirements['disjoint_parents_required'],floors=requirements['positive_floors'],
        independent_parents=0, conversion=None, required_remaining=requirements['disjoint_parents_required']))

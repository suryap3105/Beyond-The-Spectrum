from base7 import *
import tarfile
import numpy as np
from scipy.spatial import cKDTree
from spectral7 import validate
MAP={'Ib':'Ib','Ic':'Ic','Ic-BL':'Ic_BL','Ibn':'Ibn','Ib/c':'Ibc_unspecified','Ia-norm':'normal',
     'Ia-91bg-like':'91bg','Ia-91T-like':'peculiar_Ia','II':'normal_II','IIb':'IIb','IIn':'IIn'}
def canon(n):
    key=re.sub('^(sn|at)(?=[12][0-9]{3}[a-z])','',safeid(n))
    return '' if key in ('unknown','nan','na','null','none') else key
def load_yse(p,md):
    need(hashlib.md5(p.read_bytes()).hexdigest()==md,'YSE published digest')
    data={}
    with tarfile.open(p)as t:
        for item in t:
            if not item.isfile():continue
            b=t.extractfile(item).read();lines=b.decode().splitlines()
            meta={l.split(':',1)[0]:l.split(':',1)[1].strip()for l in lines if ':' in l and not l.startswith('OBS:')}
            n=meta['SNID']
            need(n not in data and item.name.endswith('/'+n+'.snana.dat'),'YSE duplicate/name')
            lc=[]
            for i,l in enumerate(lines):
                if l.startswith('OBS:'):
                    _,time,band,field,flux,error,mag,me,flag=l.split()
                    lc.append(dict(parent=n,line=i+1,mjd=time,filter=band,field=field,flux=flux,error=error,mag=mag,mag_error=me,
                          flag=flag,scale='unknown',instrument='YSE PS1' if band in 'griz' else 'YSE ZTF code',exposure_verified=False))
            data[n]=(meta,lc,h(b))
    return data
def xyz(a,b):
    a,b=number(a),number(b)
    if a is None or b is None or not(0<=a<360 and -90<=b<=90):return None
    a,b=map(math.radians,(a,b));return (math.cos(a)*math.cos(b),math.sin(a)*math.cos(b),math.sin(b))
def groups(records):
    link=list(range(len(records)));seen={};coords=[];index=[]
    def root(i):
        while i!=link[i]:
            link[i]=link[link[i]];i=link[i]
        return i
    def union(i,j):
        a,b=root(i),root(j);link[max(a,b)]=min(a,b)
    for i,r in enumerate(records):
        for k in r['keys']:
            if k:union(i,seen.setdefault(k,i))
        pt=xyz(r['ra'],r['dec'])
        if pt:coords.append(pt);index.append(i)
    if coords:
        for a,b in cKDTree(coords).query_pairs(2*math.sin(math.radians(10/3600)/2)):union(index[a],index[b])
    return [root(i) for i in range(len(records))]
def forecast(raw,reviewed,eligible):
    need(0<=eligible<=reviewed<=raw,'funnel')
    # No conversion is estimated until a complete, representative screening batch is observed.
    if not reviewed or reviewed!=raw:return dict(observed_yield=None,forecast=None,reason='incomplete independent follow-up')
    from scipy.stats import beta
    lower=0 if not eligible else float(beta.ppf(.05,eligible,raw-eligible+1))
    return dict(observed_yield=eligible/raw,forecast=lower,reason='one-sided 95% lower conditional on representative independent sampling')
def build(v,o):
    root=o/'recruitment'
    y=load_yse(I/'yse.tgz','118c0f3cf86e214569836601e1acf0c8')
    cut=load_yse(I/'yse4.tgz','7d928b363c9cfb6cb16b682a7b020aa6')
    need(set(TIER)<=set(cut) and set(cut)<=set(y),'variant mismatch')
    meta0={a['target'].split()[1]:a for a in rows(I/'kit/candidate_manifest.csv')}
    kit=read(I/'kit/hashes.json')
    for p in (I/'kit').glob('*.csv'):need(sha(p)==kit['files']['OANet_07_Acquisition_Kit/'+p.name],'kit')
    register=[];ps1=[];obs=[];selected=[];aliases=defaultdict(set)
    for n,(meta,lc,b) in sorted(y.items()):
        def key(r):return (r['mjd'],r['filter'],r['flux'],r['error'])
        clipped=cut[n][1] if n in cut else []
        unmatched=sum((Counter(map(key,clipped))-Counter(map(key,lc))).values())
        register.append(dict(name=n,hash=b,selected_hash=cut[n][2] if n in cut else '',ra=meta['RA'].split()[0],dec=meta['DECL'].split()[0],
                            spec_class=meta.get('SPEC_CLASS','NA'),rows=len(lc),selected=len(clipped),unmatched_selected=unmatched,
                            host=meta.get('VETTED_HOST_GALAXY_NAME',''),redshift=meta.get('REDSHIFT_FINAL','')))
        if n in TIER:
            obs.extend(lc);selected.extend(clipped)
            aliases[n].update(canon(t)for t in meta0[n]['aliases'].split(';'))
            dump(root/'tier1'/(n+'.json'),dict(archive=meta,source=meta0[n],available=True,approved=False))
            for q in rows(I/(n+'.ps1.csv')):
                ps1.append(dict(parent=n,detectID=q['detectID'],imageID=q['imageID'],mjd=q['obsTime'],filterID=q['filterID'],
                            flux=q['psfFlux'],error=q['psfFluxErr'],zp=q['zp'],source=sha(I/(n+'.ps1.csv')),
                            before_event=float(q['obsTime'])<min(float(u['mjd'])for u in lc),associated=False))
    table(root/'yse.csv',register)
    table(o/'photometry/yse_native_codes.csv',obs)
    table(o/'photometry/yse_selected_variant.csv',selected)
    table(o/'photometry/ps1_field.csv',ps1)
    prior=rows(v/'recruitment/prospective_candidates.csv')
    rec=[];spectra=Counter();photo=Counter();osc=[];ancillary=[]
    for row in rows(I/'extra_sources.csv'):
        n=row['name'];aliases[n].add(canon(row['alias']))
        if row['result']=='retrieved':
            p,=[src for src in (I/'web').glob('tns_'+n+'_*') if src.suffix!='.zip']
            a=validate(np.loadtxt(p)[:,:2]);spectra[n]+=1
            row.update(sha256=sha(p),samples=len(a),start=a[0,0],end=a[-1,0])
        ancillary.append(dict(row,url='https://www.wis-tns.org/object/'+n))
    table(root/'additional_tns.csv',ancillary)
    for r in rows(o/'spectroscopy/quality/acquired.csv'):spectra[canon(r['object'])]+=1
    for a in claims():
        if a.get('sha256'):
            f=I/a['file']
            if not f.exists():f=I/'web'/a['file']
            need(sha(f)==a['sha256'],a['file'])
            if a.get('archive_sha256'):
                archive_path=I/'web'/a['archive']
                need(sha(archive_path)==a['archive_sha256'],'zip digest')
                with zipfile.ZipFile(archive_path)as z:
                    need(z.testzip() is None and z.read(a['file'])==f.read_bytes(),'export checksum')
            if 'raw.githubusercontent.com/astrocatalogs/sne-' not in a['url']:continue
            key,s=next(iter(read(f).items()));name=canon(key)
            valid=0
            for spec in s.get('spectra',[]):
                try:validate([q[:2]for q in spec['data']]);valid+=1
                except (KeyError,TypeError,ValueError):pass
            spectra[name]+=valid;photo[name]+=len(s.get('photometry',[]))
            same={canon(t['value']) for t in s.get('alias',[])}|{name}
            aliases[name].update(same)
            osc.append(dict(name=key,aliases='|'.join(sorted(same)),literal_type='|'.join(t['value'] for t in s.get('claimedtype',[])),
                       spectra=len(s.get('spectra',[])),valid_grids=valid,photometry=photo[name],file=f.name,sha256=sha(f)))
    table(root/'targeted_osc.csv',osc)
    for r in prior:
        n=canon(r['source_name'])
        rec.append(dict(source='0.6',name=n,keys={canon(s) for s in r['aliases'].split('|')}|{n,r['parent_id']}|aliases[n],ra=r['ra'],dec=r['dec'],row=r))
    for r in register:
        n=canon(r['name']);rec.append(dict(source='YSE',name=n,keys={n}|aliases[n],ra=r['ra'],dec=r['dec'],row=r))
    for r in osc:
        n=canon(r['name']);rec.append(dict(source='OSC',name=n,keys={n}|aliases[n],ra='',dec='',row=r))
    for r in ancillary:
        n=canon(r['name']);rec.append(dict(source='TNS',name=n,keys={n}|aliases[n],ra='',dec='',row=r))
    g=groups(rec);pools=defaultdict(list)
    for r,j in zip(rec,g):pools[j].append(r)
    queue=[];extra=[];linkage=[]
    for pool in pools.values():
        old=[r['row'] for r in pool if r['source']=='0.6']
        matched=[r['row']for r in pool if r['source']=='YSE']
        tns=[r['row']for r in pool if r['source']=='TNS']
        labels={r['subtype'] for r in old}
        labels.update(MAP.get(r['spec_class'].removeprefix('SN '),'unresolved') for r in matched if r['spec_class']!='NA')
        labels.update(MAP.get(r['source_type'],'unresolved') for r in tns)
        names=sorted({r['name'] for r in pool})
        block=digest(names)
        for r in pool:
            if r['source']!='0.6':linkage.append(dict(group=block,source=r['source'],name=r['name'],prior_groups=len(set(k['parent_id']for k in old)),
                                        prior_use=any(k['prior_match']=='True'for k in old),labels='|'.join(sorted(labels)),eligible=False))
        count=sum(spectra[k] for k in names)
        light=sum(r['rows'] for r in matched)+sum(photo[k]for k in names)
        for k in old:
            if k['preliminary_clear']!='True':continue
            tier=1 if k['source_name'] in TIER else 2
            queue.append(dict(parent_id=k['parent_id'],source=k['survey'],name=k['source_name'],tier=tier,group=block,
                original=k['historical_classification'],subtype=k['subtype'],cross_type='|'.join(sorted(labels)),conflict=len(labels-{'unresolved'})>1,
                incomplete_label='unresolved' in labels,
                prior_collision=any(a['prior_match']=='True' for a in old),duplicate_review=len(old)>1 or len(matched)>1,
                spectra_grids=count,light_curve_rows=light,host_proposal=bool(matched or int(k['host_candidate_count']or 0)),
                priority_score=4*int(bool(count))+2*int(bool(light))+int(bool(matched or int(k['host_candidate_count']or 0))),
                state='EVIDENCE_PENDING',reviewed=False,eligible=False))
        if not old and matched:
            extra.append(dict(name=matched[0]['name'],group=block,literal=matched[0]['spec_class'],labels='|'.join(sorted(labels)),
                        source='YSE',tier=3,eligible=False,prior_use='unverified',cross_match_required=True))
    need(len(queue)==len(set(r['parent_id']for r in queue))==697,'lead inventory')
    queue.sort(key=lambda r:(r['tier'],r['conflict'] or r['prior_collision'] or r['duplicate_review'],-r['priority_score'],r['name']))
    table(root/'leads.csv',queue);table(root/'crosswalk.csv',linkage);table(root/'additional.csv',extra)
    funnel=[]
    for group in ['all','FrankenBlast','OSC-literature']+sorted({r['subtype']for r in queue}):
        group_rows=[r for r in queue if group in ('all',r['source'],r['subtype'])]
        funnel.append(dict(group=group,discovered=len(group_rows),with_grids=sum(r['spectra_grids']>0 for r in group_rows),
                       with_photometry=sum(r['light_curve_rows']>0 for r in group_rows),identity_verified=0,subtype_verified=0,
                       evidence_complete=0,independence_verified=0,independent_reviewed=0,eligible=0,**forecast(len(group_rows),0,0)))
    table(root/'funnel.csv',funnel)
    dump(root/'requirements.json',dict(read(v/'recruitment/requirements.json'),stage3_candidates=len(extra),qualified=0,forecast=None))
    return {n:y[n][:2] for n in TIER},queue

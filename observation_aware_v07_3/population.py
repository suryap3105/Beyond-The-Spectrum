from core import *
from scipy.stats import binom,poisson,nbinom
import itertools
def graph(out,reg,hosts,pairs):
    p=out/'dependence'
    edges=[]
    def add(a,b,k,st,src):
        edges.append(dict(a=a,b=b,relationship=k,state=st,evidence=src))
    for status in ['verified','suspected','unknown','disproved']:
        file=P/('dependence/'+status+'_edges.csv')
        for x in rows(file):
            add(x['source_node'],x['target_node'],x['edge_type'],x['status'],x['evidence_locator'])
    ids=defaultdict(list)
    for x in reg:
        ids[canon(x['name'])].append(x['record'])
        for z in x['aliases']:ids[canon(z)].append(x['record'])
    for i,x in enumerate(pairs,2):
        add(x['left'],x['right'],'SCREEN_IDENTITY','SUSPECTED','recruitment/identity_pairs.csv#'+str(i))
    for i,x in enumerate(rows(out/'recruitment/archive_links.csv'),2):
        for a in set_sorted(ids[canon(x['name'])]):
            add(a,x['pid'] or 'external:'+x['candidate'],'PRIOR_USE' if x['prior']=='True' else 'ARCHIVE_ALIAS','SUSPECTED','recruitment/archive_links.csv#'+str(i))
    for i,x in enumerate(hosts,2):
        key=canon(x['galaxy'])
        if key:add(x['record'],'host:'+key,'CANDIDATE_HOST','SUSPECTED','recruitment/host_proposals.csv#'+str(i))
    for i,x in enumerate(rows(out/'timing/products.csv'),2):
        u='ATLAS:'+x['obs'];src='timing/products.csv#'+str(i)
        for uid in set_sorted(ids[x['name']]):add(uid,u,'REQUESTED_TARGET','VERIFIED',src)
        for key in ['flat','dark','mask','reference_directory','template']:
            add(u,key+':'+x[key] if x[key] else '',key.upper()+'_PATH','SUSPECTED' if x[key] else 'UNKNOWN',src)
    for i,x in enumerate(rows(out/'archives/ztf_products.csv'),2):
        u='ZTF:'+x['expid'];src='archives/ztf_products.csv#'+str(i)
        for uid in set_sorted(ids[x['name']]):add(uid,u,'IMAGE_FOOTPRINT','VERIFIED',src)
        for rf in json.loads(x['possible_ref']):add(u,'ZTF_REF:'+rf,'POSSIBLE_REFERENCE','SUSPECTED',src)
        if not x['verified_reference']:add(u,'','PHYSICAL_REFERENCE','UNKNOWN',src)
    for i,x in enumerate(rows(out/'spectra/evidence.csv'),2):
        for uid in set_sorted(ids[canon(x['event'])]):add(uid,'spectrum:'+x['source'],'SOURCE_SPECTRUM','VERIFIED','spectra/evidence.csv#'+str(i))
    table(p/'edges.csv',edges)
    assets={}
    for d in ['phase','recruitment','hosts','archives','spectra','timing','reader_packets','dependence']:
        assets[d]=files(out/d)
    assets['predecessor']=load(P/'dependence/dependency_report.json')['graph_hash']
    assets['rules']=sha(R/'config/dependency_rules.json')
    assets['acquisition']=files(S)
    save(p/'binding.json',assets)
    key=sha(p/'binding.json')
    save(p/'status.json',dict(graph=key,counts=dict(Counter(x['state'] for x in edges)),components=None,independence='UNRESOLVED',window_assignment=False))
    return key
def set_sorted(v):return sorted(set(v))
def floor_probability(n,counts,posterior=False):
    # Exact coefficient of the product of five truncated series conditional on their total.
    floors=np.array([30,30,15,10,15])
    if n<sum(floors):return 0.
    idxs=np.arange(n+1)
    if posterior:
        alpha=np.array(counts)+.5;p=sum(alpha)/(sum(alpha)+n)
        pmf=nbinom.pmf(idxs,alpha[:,None],p);den=nbinom.pmf(n,sum(alpha),p)
    else:
        pmf=poisson.pmf(idxs,n*np.array(counts)[:,None]/sum(counts));den=poisson.pmf(n,n)
    pmf[idxs<floors[:,None]]=0
    coeff=np.array([1.])
    for v in pmf:coeff=np.convolve(coeff,v)[:n+1]
    return min(1.,float(coeff[n]/den))
def feasibility(out,reg,graph_hash):
    d=out/'statistics'
    req=load(R/'config/eligibility_rules.json')
    grid=[];cross=[];quant=[]
    for x in rows(Q/'results/floors.csv'):
        if x['unspecified_minimum']!='15':continue
        n=int(x['positive_n']);counts=[int(x[k]) for k in ['Ib','Ic','Ic_BL','Ibn','Ibc_unspecified']]
        p=floor_probability(n,counts,x['historical_uncertainty']=='True')
        need(abs(p-float(x['floor_probability']))<1e-9,'floor replay')
        grid.append(dict(**x,recomputed=p))
        if n!=180:continue
        for target in [.5,.8,.9,.95]:
            lo,hi=99,1800
            while hi>lo+1:
                m=(lo+hi)//2
                if floor_probability(m,counts,x['historical_uncertainty']=='True')>=target:hi=m
                else:lo=m
            prob=floor_probability(hi,counts,x['historical_uncertainty']=='True')
            quant.append(dict(period=x['period'],uncertain=x['historical_uncertainty'],target=target,positive_n=hi if prob>=target else '>1800',probability_at_bound=prob))
    table(d/'floor_grid.csv',grid);table(d/'positive_requirements.csv',quant)
    # Joint probability for an entire evaluation stream. Exhaustive disjoint class map,
    # illustrative fractions, no time or review-yield prediction.
    mix=[62,88,49,26,7]
    for count,rate in itertools.product([2300,3000,5000,8000,12000],[.03,.05,.083,.12]):
        mu=[count*p*rate/sum(mix) for p in mix]+[count*(1-rate)]
        data=np.array([1.])
        for m,b in zip(mu[:-1],[30,30,15,10,15]):
            k=np.arange(min(count-2200,int(m+14*math.sqrt(m)+80))+1)
            data=np.convolve(data,np.where(k>=b,poisson.pmf(k,m),0))[:count-2200+1]
        k=count-np.arange(len(data))
        prob=np.dot(data,poisson.pmf(k,mu[-1]))/poisson.pmf(count,count)
        cross.append(dict(evaluation_n=count,assumed_positive_fraction=rate,all_count_floors=prob,
            calibration_included=False,design_approval=False))
    table(d/'windows.csv',cross)
    table(d/'shortfalls.csv',rows(P/'recruitment/shortfalls.csv'))
    table(d/'numerical_checks.csv',rows(P/'statistics/numerical_audit.csv'))
    for p in sorted((P/'statistics/review_requests').glob('*.json')):
        q=load(p);q.update(graph_hash=graph_hash,release='OANet-0.7.3',status='PENDING',reviewer=None,signature=None,
            binding=sha(d/'windows.csv'),protocol=sha(R/'config/experiment.json'))
        save(d/'review_requests'/p.name,q)
    coverage=[]
    for kind,subset in by(reg,'kind').items():
        for name,group in by(subset,'source_label').items():
            coverage.append(dict(kind=kind,literal=name,records=len(group),review_groups=len(set(x['review_group'] for x in group)),
                host_proposed=sum(x['host_proposals']>0 for x in group),spectral_date=sum(bool(x['spectral_dates']) for x in group),
                warnings=sum(bool(x['group_flags']) for x in group),approved=0))
    table(d/'coverage.csv',coverage)
    prev=idx(rows(P/'decision_ledger.csv'),'parent_id')
    gates=[]
    for x in reg:
        uid=x['record']
        z=dict(record=uid,prior=prev[uid]['decision_id'],graph=graph_hash,decision='WITHHELD',calibration=False,evaluation=False,
            identity='PENDING',classification='DISPUTED' if any('conflict' in i or 'transition' in i for i in x['flags']) else 'PENDING',
            spectroscopy='UNREVIEWED' if x['spectral_dates'] else 'UNKNOWN',photometry='NO_APPROVED_PHASE',
            host='PENDING' if x['host_proposals'] else 'UNKNOWN',independence='UNKNOWN',statistics='PENDING',recruitment='NO_CENSUS',authorization='NONE')
        need(set(req['gates'])<=z.keys(),'gate set')
        gates.append(dict(**z,id=digest(enc(z).encode())))
    table(out/'eligibility.csv',gates)
    save(out/'decision.json',dict(release='OANet 0.7.3',author='Surya',qualification='WITHHELD',approved=0,forecast=None,
        minimum=req['minimum'],graph=graph_hash,H='frozen',B='frozen',V11=False,training=False,model_evaluation=False,
        windows=[],approved_rank=None,independent_reads=0,initial_reads_required=42,external_reports=0,independent_components=None))

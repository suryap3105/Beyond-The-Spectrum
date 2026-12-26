import gzip
from evidence.common import *
from .independent_solver import independent,CUT,D
S=ROOT/'statistical_review/frozen_spec'
sys.path.insert(0,str(S/'candidate'))
import robust_bound
from interval_arithmetic import precompute,bound,LIMIT

def attempt(sizes,n,u=0,ind=True):
    witness=robust_bound.solve(tuple(sizes),n,ind,u)
    return compare(witness)

def compare(w):
    sizes=tuple(w['sizes'])
    need(robust_bound.verify(w),'reference witness')
    k,second=independent(sizes,w['n'],w.get('x'),w.get('mu'),w['unknown'],w['independent'])
    upper=w.get('upper')
    need(k==w['rank'],'rank disagreement')
    if second is not None:
        need(D(upper)>=second and D(upper)-second<=max(abs(second),D('1e-300'))*D('1e-60'),'directed bound')
        if k and k<(w['n']+1)//100:
            need(bound(precompute(sizes,w['x'],w['mu']),w['x'],k+1)>LIMIT,'next rank')
    return dict(reference_upper=upper,computed_bound=str(second) if second is not None else None,
        certified_rank=k,validation_status='NUMERICAL_AGREEMENT',rounding_direction='reference upward, independent nearest',
        withhold_reason='no population certificate' if k else 'no positive rank or invalid design')

def build(out,graph_hash):
    spec=sha(S/'hashes.sha256')
    protocol=load(S/'reference/protocol.json')
    budget=load(S/'error_budget.json')
    need(sha(S/'reference/protocol.json')==config('experiment')['protocol_hash'] and
         protocol['operator']=='>' and protocol['ceiling']==[32,1410] and
         sum(map(D,budget['calibration']))==D('.01') and sum(map(D,budget['evaluation']))==D('.04')
         and LIMIT==CUT,'frozen budget')
    with gzip.open(S/'exact_witnesses/witnesses.json.gz') as f: witnesses=json.load(f)
    checks=[];cache={}
    def add(name,w,allowed):
        h=digest(encode(w))
        if h not in cache:cache[h]=compare(w)
        checks.append(dict(certificate_id=digest(spec+name+h),case=name,input_hash=h,specification_hash=spec,
              solver_version='0.7.1-log',numerical_precision=112,**cache[h],design_conditions=allowed,
              usable_rank=0,qualification='WITHHELD'))
    cases=rows(S/'counterexamples/cases.csv')
    need(len(cases)==28 and cases==load(S/'expected_results.json'),'challenges')
    for r in cases:
        w=witnesses[r['witness']]
        need(w['rank']==int(r['diagnostic_rank']),'witness rank')
        need((w['rank'] if r['assumptions_satisfied']=='True' else 0)==int(r['selected_rank']),'assumption hold')
        add(r['n']+'/'+r['case'],w,r['assumptions_satisfied'])
    for name,sizes,n,u,flag in [('min',[1]*1500,1500,0,True),('max',[1]*100000,100000,0,True),
           ('single',[100000],100000,0,True),('skew',[99990]+[1]*10,100000,0,True),
           ('below',[1499],1499,0,True),('above',[100001],100001,0,True),
           ('unknown',[1499],1500,1,True),('no independence',[1]*1500,1500,0,False)]:
        add(name,robust_bound.solve(tuple(sizes),n,flag,u),'synthetic')
    p=out/'statistics'
    table(p/'numerical_audit.csv',checks)
    claims=rows(S/'counterexamples/cases.csv')
    table(p/'assumption_failures.csv',[r for r in claims if r['assumptions_satisfied']!='True'])
    for role,title in [('proof','Verify quantiles, ties, arbitrary within-block dependence, dual witness and multiplicity'),
      ('numerics','Reproduce all ranks with directed bounds and challenge the independent log calculation'),
      ('dependence','Examine unresolved exposure, host, calibration, shared reduction and cross-window links'),
      ('population','Check real sampling, composition, omissions, survey shifts and selection in both windows')]:
        save(p/'review_requests'/(role+'.json'),dict(role=role,scope=title,graph_hash=graph_hash,
             specification_hash=spec,required='Independent signed report with evidence, limitations and decision',
             status='PENDING',reviewer=None,signature=None))
    save(p/'decision.json',dict(checked=len(checks),sealed=len(cases),graph_hash=graph_hash,
         reference_spec=spec,external_approvals=[],population_certificate='PENDING',approved_rank=None,
         status='WITHHELD'))

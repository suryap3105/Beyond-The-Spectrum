"""Deterministic negative-tail stress tests. This module cannot authorize an enrollment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base7 import *
from fractions import Fraction as F
from decimal import Decimal,localcontext
from functools import lru_cache

REQUESTS={'probability':'Check the quantile implication, chord and heterogeneous dual bound, including atoms.',
          'numerics':'Independently verify the outward arithmetic, rational reference, optimizer trace and rank cap.',
          'sampling':'Justify the target mixture, score-independent selection, fixed window and disjoint evaluation.',
          'astronomy':'Check hosts, unresolved linkage, shared template and calibration effects against the observed graph.'}
CASES=('giant','small_low','mixed','largest','survey_subset','false_merge','false_split','template','calibration',
       'selection','ties','unknown','cross_window','target_shift')
BAD={'survey_subset','false_split','template','calibration','selection','unknown','cross_window','target_shift'}
def definition(n,s,pattern):
    p=F(32,1410)
    true=declared=pattern(n,'iid')
    risk=(p,)*len(true)
    if s=='giant':
        true=declared=pattern(n,'giant');risk=(2*p,)+(F(0),)*(len(true)-1)
    if s=='small_low':
        true=declared=(1,)*(n//2)+(2,)*(n//4)
        risk=(p/2,)*(n//2)+(3*p/2,)*(n//4)
    if s in ('mixed','largest'):
        from exact_reference import allocation
        true=declared=pattern(n,'unequal')
        risk=tuple(allocation(true,'large' if s=='largest' else 'mixed'))
    if s=='survey_subset':
        true=(n//4,)*4;risk=(4*p,F(0),F(0),F(0))
    if s=='false_merge':declared=pattern(n,'ten')
    if s in ('template','false_split','calibration','unknown','cross_window'):
        size={'template':100,'false_split':50,'calibration':500,'unknown':100,'cross_window':n}[s]
        true=(size,)*(n//size);risk=(p,)*len(true)
        if s=='unknown':declared=(1,)*(n-2)
    if s=='selection':risk=(F(0),)*n
    if s=='target_shift':risk=(p/4,)*n
    if s=='ties':risk=(F(1,25),)*n
    return declared,true,risk,2 if s=='unknown' else 0

def run(v,path):
    sys.path.insert(0,str(v/'statistics'))
    import rank_solver as rs, robust_bound as rb, exact_reference as ex, interval_arithmetic as ia
    rs.pin()
    @lru_cache(None)
    def tail(b,q,k):
        if k<=0:return ''
        return float(ex.discrete(b,q,k))
    out=[];proof={};parts={}
    for n in (3000,6000):
        for scenario in CASES:
            declared,b,q,u=definition(n,scenario,rs.pattern)
            need(sum(b)==n and sum(declared)+u==n and len(q)==len(b),'sizes')
            ranks,c=rs.compare(declared,u,True)
            need(rb.verify(c),'candidate check')
            key=digest([declared,u]);proof[key]=c
            k=c['rank'];satisfied=scenario not in BAD
            next_u='';failure='withheld'
            if 'x' in c:
                base=ia.precompute(declared,c['x'],c['mu'])
                next_u=str(ia.bound(base,c['x'],k+1))
                failure='nominal cap' if k==(n+1)//100 else 'same witness exceeds safety limit'
                if k<(n+1)//100:need(Decimal(next_u)>ia.LIMIT,'next rank')
            error=tail(b,q,k)
            if satisfied and k:need(error<=float(c['upper'])+1e-16,'exact adverse violation')
            parts[str(n)+'/'+scenario]=dict(actual_blocks=b,risks=[str(x) for x in q],declared_witness=key)
            out.append(dict(n=n,case=scenario,witness=key,unknown=u,diagnostic_rank=k,selected_rank=k if satisfied else 0,
                reference_rank=ranks['maximum'],exact_tail=error,next_exact=tail(b,q,k+1) if 'x'in c else '',
                nominal_exact=tail(b,q,(n+1)//100),conditional_upper=c.get('upper',''),next_upper=next_u,next_rank_reason=failure,
                assumptions_satisfied=satisfied,mathematical_certificate=bool(k),population_assumption_certificate=False,
                method_withheld=not (satisfied and k),qualification_status='WITHHELD'))
    table(path/'counterexamples/cases.csv',out)
    for name,prop in [('partitions',parts),('witnesses',proof)]:put(path/'exact_witnesses'/(name+'.json.gz'),gzip.compress(enc(prop),mtime=0))
    return out

def build(v,o):
    path=o/'statistics'
    for d,f in [('reference',v.parent/'v10_n8_qualification_102'),('candidate',v/'statistics')]:
        for p in f.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:put(path/d/p.relative_to(f),p.read_bytes())
    # Include the original portable package unaltered, with its own archived relative imports.
    put(path/'original_review.zip',(v/'reports/qualification_review.zip').read_bytes())
    text=(v/'reports/statistical_review.md').read_text(encoding='utf8')
    for name,start,end in [('population_assumptions','### Population','### Derivation'),('mathematical_derivation','### Derivation','### Frozen'),
                            ('error_budget','### Frozen','### Exact'),('tie_handling','For each arm use','### Derivation')]:
        put(path/'protocol'/(name+'.md'),'# Frozen 0.6 review excerpt\n\n'+text[text.index(start):text.index(end)])
    put(path/'protocol/dependence_contract.md',(D/'dependence_contract.md').read_bytes())
    run(v,path)
    for k,q in REQUESTS.items():dump(path/'independent_review'/(k+'.json'),dict(role=k,question=q,received=False,approved=False))
    dump(path/'decision.json',dict(mathematical_certificate=None,population_assumption_certificate=False,
         qualified_negatives=0,rank=0,qualification_status='WITHHELD',external_approvals=[],reasons=['no real eligible population','four reviews outstanding']))
    put(path/'replay.md',(D/'stats_instructions.md').read_bytes())
    pack={p.relative_to(o).as_posix():p.read_bytes() for p in path.rglob('*') if p.is_file()}
    for k in ['base7.py','challenge7.py']:pack[k]=(D/k).read_bytes()
    archive(o/'independent_review/statistics.zip',pack)
if __name__=='__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        with zipfile.ZipFile(D/'statistics/original_review.zip')as z:z.extractall(p)
        run(p/'observation_aware_v06',p/'new')
        for k,d in snapshot(p/'new').items():need(sha(D/'statistics'/k)==d,k)
        print('Replayed 28 challenges')

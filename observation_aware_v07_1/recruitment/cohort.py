from evidence.common import *

def allocate(approved):
    seen=set();units=defaultdict(set)
    for r in approved:
        need(r['parent_id'] not in seen,'repeated parent')
        seen.add(r['parent_id'])
        need(r['split'] in ['CALIBRATION','EVALUATION','RESERVED','NOT_ELIGIBLE'],'window')
        if r['split'] in ['CALIBRATION','EVALUATION']:
            need(r['status']=='ELIGIBLE' and r['dependence_component_id'] and r['signed_window'],'unverified assignment')
            units[r['dependence_component_id']].add(r['split'])
    need(all(len(v)==1 for v in units.values()),'cross-window unit')
    return approved

def build(out,ds):
    cohort=allocate([dict(cohort_id=REL,parent_id=d['parent_id'],**{'class':None},subtype=None,
            qualification_decision_id=d['decision_id'],dependence_component_id=None,
            split='NOT_ELIGIBLE' if d['final_status']!='ELIGIBLE' else 'RESERVED',status=d['final_status'],
            signed_window=None,allocation_method='hold unless separately authorized',allocation_timestamp=STAMP) for d in ds])
    table(out/'recruitment/cohort.csv',cohort)
    need(not any(r['split'] in ['CALIBRATION','EVALUATION'] for r in cohort),'release has no approved windows')
    rules=config('eligibility_rules')['minimum']
    requirements={'calibration_negative':rules['calibration_negatives'],'calibration_positive':rules['calibration_positive'],
        'evaluation_negative':rules['evaluation_negatives'],**rules['positive_floors']}
    need(sum(requirements.values())==3801,'floor drift')
    table(out/'recruitment/shortfalls.csv',[dict(cohort=k,required=v,approved=0,shortfall=v) for k,v in requirements.items()])

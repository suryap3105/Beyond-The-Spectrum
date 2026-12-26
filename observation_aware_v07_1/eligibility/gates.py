from evidence.common import *
from .authorization import scientific_gate

REQUIRED=tuple(config('eligibility_rules')['gates'])

def evaluate_parent(gates):
    statuses=[gates.get(k,{}).get('gate_status','UNKNOWN') for k in REQUIRED]
    if any(s in ('FAIL','REVOKED') for s in statuses):return 'NOT_ELIGIBLE'
    if all(s=='PASS' and gates[k].get('evidence_ids') and gates[k].get('decision_reason') for s,k in zip(statuses,REQUIRED)):
        return 'ELIGIBLE'
    return 'WITHHELD'

def derive(uid,gates,scope,available,envelopes):
    result={k:v.copy() for k,v in gates.items()}
    for k in REQUIRED:
        if k in envelopes:
            result[k]=scientific_gate(envelopes[k],k,uid,scope,available)
        elif result.get(k,{}).get('gate_status')=='PASS':
            raise ValueError('unsigned approval')
    return result,evaluate_parent(result)

def entry(uid,gates,status,scope,previous=None):
    gh=digest(encode(gates))
    return dict(decision_id=digest(encode([uid,scope,gh,status,previous])),parent_id=uid,release_id=REL,
         previous_decision_id=previous,new_status=status,gate_results_hash=gh,evidence_manifest_hash=scope,
         decision_reason='Evidence incomplete' if status=='WITHHELD' else 'Derived from required gates',
         reviewer='eligibility engine',signed_at_utc=None,revocation_status='ACTIVE',created_at_utc=STAMP)

def append_journal(path,uid,gates,scope,available=(),envelopes=None):
    history=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
    prior=None
    for h in history:
        if h['decision']['parent_id']!=uid:continue
        d=h['decision']
        need(d['previous_decision_id']==prior and d==entry(uid,h['gates'],evaluate_parent(h['gates']),d['evidence_manifest_hash'],prior),'journal alteration')
        prior=d['decision_id']
    results,status=derive(uid,gates,scope,available,envelopes or {})
    d=entry(uid,results,status,scope,prior)
    with path.open('a',encoding='utf8',newline='\n') as f:
        f.write(encode(dict(decision=d,gates=results,envelopes=envelopes or {}))+'\n')
    return d

def history_status(journal):
    return ['REVOKED' if any(r['gate_status']=='REVOKED' for r in row['gates'].values()) else
          'SUPERSEDED' if i<len(journal)-1 else 'ACTIVE' for i,row in enumerate(journal)]

def matrix(out,records,graph_hash,input_hash):
    scope=digest(encode([input_hash,graph_hash,config('eligibility_rules'),sha(out/'statistics/decision.json'),
                      sha(out/'spectroscopy/packets.csv'),sha(out/'phase/intervals.csv'),sha(out/'hosts/host_decision.csv')]))
    ledger=[];decisions=[]
    host=rows(out/'hosts/host_decision.csv')
    notes={x['name']:x for x in rows(T/'candidate_review.csv')}
    for r,h in zip(records,host,strict=True):
        uid=r['candidate_id'];name=r['official_name']
        need(uid==h['parent_id'],'host join')
        note=notes.get(name,{})
        def gate(status,why,*evidence):
            return dict(gate_status=status,evidence_ids=list(evidence),decision_reason=why)
        g=dict(identity=gate('PENDING','alias reconciliation unsigned',r['evidence_locator']),
          classification=gate('DISPUTED' if r['conflicting'] or note.get('review')=='transition_hold' else 'PENDING',
                              'subtype unresolved, no independent votes',r['evidence_locator']),
          spectroscopy=gate('PENDING' if r['spectral_observation_dates']!='[]' else 'UNKNOWN',
                      note.get('assessment','no signed spectrum quality review'),r['evidence_locator']),
          photometry=gate('PENDING','no certified phase','phase/intervals.csv',r['evidence_locator']),
          host=gate(h['position_status'],'host unresolved','hosts/host_decision.csv#'+uid),
          independence=gate('UNKNOWN','uncertified graph',graph_hash),
          statistics=gate('PENDING','external reviews absent','statistics/decision.json'),
          recruitment=gate('PENDING','population and cohort unresolved','recruitment/registry.csv#'+uid),
          authorization=gate('PENDING','no signed approval'))
        g,status=derive(uid,g,scope,(),{})
        row=entry(uid,g,status,scope)
        ledger.append(row)
        decisions.append(validate('eligibility_decision',dict(parent_id=uid,release=REL,gates=g,
             decision_id=row['decision_id'],final_status=status)))
    need(all(d['final_status']=='WITHHELD' for d in decisions),'unauthorized promotion')
    table(out/'decision_ledger.csv',ledger)
    text(out/'eligibility/decisions.jsonl',''.join(encode(r)+'\n' for r in decisions))
    save(out/'eligibility/scope.json',dict(scope=scope,graph=graph_hash,inputs=input_hash,prior=source(V/'eligibility/decisions.csv'),
        prior_hash=sha(V/'eligibility/decisions.csv'),authorization='No final human decisions received'))
    return decisions

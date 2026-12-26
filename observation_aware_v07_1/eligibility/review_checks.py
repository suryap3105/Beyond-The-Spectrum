"""Validate external evidence before it can be considered by the gate signer."""
from evidence.common import *
from .authorization import verify
from spectral_review.adjudicate import adjudicate

def host(envelope,uid,scope,roster,candidate_ids):
    b=verify(envelope,roster,'host',uid,scope)
    r=validate('host_decision',b['record'])
    need(r['parent_id']==uid and set(r['proposed_hosts'])==set(candidate_ids),'omitted alternative')
    need(r['decision'] in ['WITHHELD','PASS','DISPUTED','REVOKED'],'host decision')
    if r['decision']=='PASS':
        need(r.get('preferred_host') in candidate_ids and r['independent_review']=='PASS','host review')
        need(set(r['alternative_hosts'])==set(candidate_ids)-{r['preferred_host']},'missing competing host')
        need(all(r[k]=='PASS' for k in ['position_status','redshift_status','host_light_status']),'host evidence')
    return r['decision']

def statistics(envelopes,roster,graph,protocol):
    roles=('proof','numerics','dependence','population')
    if set(envelopes)!=set(roles):return 'PENDING'
    people=set();keys=set()
    scope=digest(encode([graph,protocol]))
    for k in roles:
        b=verify(envelopes[k],roster,k,REL,scope)
        need(b['graph_hash']==graph and b['specification_hash']==protocol,'outdated statistical review')
        need(b['report_sha256'] in b['evidence_ids'] and b['limitations'],'missing report or limitations')
        people.add(b['reviewer']);keys.add(roster[b['reviewer']]['public_key'])
        if b['decision']!='PASS':return 'WITHHELD'
    need(len(people)==len(keys)==4,'overlapping statistical signers')
    return 'PASS'

def classification(envelope,records,roster,packet):
    pid=packet.stem
    claims=[verify(e,roster,'spectral_reader',pid,sha(packet)) for e in records]
    answers=[b['response'] for b in claims]
    need(all(r['reviewer_id']==b['reviewer'] for r,b in zip(answers,claims)),'reader substitution')
    status=adjudicate(pid,answers)
    if status!='SIGNED_ADJUDICATION_REQUIRED':return status
    b=verify(envelope,roster,'spectral_adjudicator',pid,sha(packet))
    keys=[roster[v['reviewer']]['public_key'] for v in claims+[b]]
    need(len(set(keys))==len(keys),'shared reviewer keys')
    need(set(b['review_ids'])=={r['review_id'] for r in answers},'incomplete review set')
    need(all(r['classification']==b['classification'] for r in answers),'classification mismatch')
    return b['decision']

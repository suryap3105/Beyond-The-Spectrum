"""Detached Ed25519 signatures. The technical seal never signs a scientific gate."""
from evidence.common import *
import subprocess,base64

def verify(envelope,roster,role,subject,scope):
    body=envelope['body']
    key=roster[body['reviewer']]
    need(key['active'] is True and key['role']==role and body['role']==role,'unauthorized role')
    need(body['subject']==subject and body['scope']==scope and body['release']==REL,'wrong release or stale evidence')
    need(body['signed_at_utc'].endswith('Z') and body['reason'].strip() and body['evidence_ids'],'missing signature context')
    payload=encode(dict(key=key['public_key'],message=encode(body),signature=envelope['signature']))
    result=subprocess.run([str(SIG),'-I','-B','-X','utf8',str(ROOT/'signatures.py'),'check'],
                          input=payload.encode(),capture_output=True)
    need(result.returncode==0,'invalid signature')
    return body

def freeze_submission(vault,envelope,roster,packet):
    from spectral_review.blind import protect,scan
    from spectral_review.adjudicate import response
    scan(packet)
    pid=packet.stem
    body=verify(envelope,roster,'spectral_reader',pid,sha(packet))
    answer=body['response']
    need(answer['reviewer_id']==body['reviewer'],'substitution')
    qualified=response(answer,pid)
    vault.mkdir(parents=True,exist_ok=True)
    name=digest(encode([pid,body['reviewer']]))
    # Keep conflict declarations and abstentions too, with no public response index.
    with (vault/(name+'.dpapi')).open('xb') as f:
        f.write(protect(encode(envelope).encode(),True))
    return 'REVIEW_RECEIVED' if qualified else 'RECUSED'

def read_submission(path,roster,packet):
    from spectral_review.blind import protect
    e=json.loads(protect(path.read_bytes(),False))
    return verify(e,roster,'spectral_reader',packet.stem,sha(packet))['response']

def scientific_gate(envelope,gate,subject,scope,available):
    body=verify(envelope,config('eligibility_rules')['reviewer_keys'],gate,subject,scope)
    need(set(body['evidence_ids'])<=set(available),'unresolved evidence')
    need(body['decision'] in ['PASS','FAIL','REVOKED','DISPUTED','PENDING'],'bad decision')
    return dict(gate_status=body['decision'],evidence_ids=body['evidence_ids'],decision_reason=body['reason'],
                signature_digest=digest(encode(envelope)))

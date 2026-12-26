"""Human scientific events require separately trusted keys. No local authority can promote this release."""
from base7 import *
from graph7 import realhost
from datetime import datetime,timedelta
import base64
FIELDS=('identity','original_label','spectroscopy','host','photometry','phase','independence','provenance','statistics','allocation','independent_approval','authorization')
REVIEW=('probability','numerics','sampling','astronomy')
BASIC=('identity','original_label','host','photometry','phase','independence','provenance','allocation')
ROLES=(*BASIC,*REVIEW,'reader','adjudicator','independent_approval','authorization')
STATES=('DISCOVERED','SCREENED','EVIDENCE_PENDING','INDEPENDENT_REVIEW','ADJUDICATION','ELIGIBLE_PENDING_AUTHORIZATION','AUTHORIZED')
FORBIDDEN={'fd6d8d51f135db0ac4de7938c95163b6c37b8483ad688d965c6ec4ae7d2d54e3',
 '8a63e603a7fc7798142f94cb5f7a7a024e2359d85889d35c29a323624a57696e',
 '5fa5f33346b1e0deaef0967a3b58ad66dcf5f3fc350b169179231e77b3d6cc7a','49ef1e53a280ee6a1bba25f334a62f62ede3cf9525be90bbdd59f05536196311'}
def hashok(s):return isinstance(s,str) and bool(re.fullmatch('[a-f0-9]{64}',s)) and s!=ZERO
def signed(key,body):
    return dict(body=body,signature=base64.b64encode(key.sign(enc(body))).decode())
def check(k,r):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    need(set(r)=={'body','signature'} and hashok(k),'envelope')
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(k)).verify(base64.b64decode(r['signature'],validate=True),enc(r['body']))
    return r['body']
def utc(t):
    d=datetime.fromisoformat(t)
    need(d.utcoffset()==timedelta(0),'UTC')
    return d
def agreement(reads):
    if len({r['reader_id']for r in reads})<2:return False
    labels=set()
    for r in reads:
        if r['identity_blinded'] is not True or r['informative'] is not True or r['alternative_explanations'] or r['confidence'] not in ('medium','high'):return False
        if not r['features'] or not all(isinstance(x,dict) and (number(x.get('wavelength')) or 0)>0 and str(x.get('interpretation','')).strip() for x in r['features']):return False
        if not all(isinstance(r[k],str) and safeid(r[k]) not in ('','na','unknown','uncertain','none','unresolved') for k in ('phase_assessment','velocity_consistency','rationale')):return False
        a,b=r['helium_assessment'],r['hydrogen_assessment']
        if a not in ('present','absent') or b not in ('present','absent'):return False
        subtype=r['subtype']
        if subtype not in ('Ib','Ic','Ic_BL','Ibn','Ia','II','IIb','IIn','Iax','Ia_pec'):return False
        if r['family']!=('thermonuclear' if subtype in ('Ia','Iax','Ia_pec') else 'core_collapse'):return False
        if subtype in ('Ib','Ic') and (b!='absent' or a!=('present' if subtype=='Ib' else 'absent')):return False
        labels.add((r['family'],subtype,a,b,r['phase_assessment']))
    return len(labels)==1

def evaluate(c,records=()):
    by=defaultdict(list)
    for i,r in enumerate(records):by[r['role']].append((i,r))
    def ok(k):
        return bool(by[k]) and all(e['decision']=='approve' for _,e in by[k])
    def later(k,*requires):
        return ok(k) and all(by[x] and by[x][-1][0]<by[k][-1][0]for x in requires)
    checks={k:c['facts'][k] is True and ok(k) for k in BASIC}
    checks['host']&=realhost(c['host']) and c['host'] in c['proposals']
    checks['independence']&=bool(checks['host'] and c['partition_ready'] is True and hashok(c['graph_hash']))
    reads=[e['response'] for _,e in by['reader']]
    agree=agreement(reads)
    checks['spectroscopy']=bool(c['facts']['spectroscopy'] is True and hashok(c['packet_hash']) and c['samples']>=10 and
          agree and later('adjudicator','reader') and by['adjudicator'][-1][1]['label']==reads[0]['subtype'])
    checks['statistics']=bool(c['facts']['statistics'] is True and c['population'] is True and c['math'] is True and all(ok(k) for k in REVIEW))
    checks['independent_approval']=later('independent_approval',*BASIC,*REVIEW,'adjudicator','reader')
    checks['authorization']=later('authorization','independent_approval') and c['purpose']=='development'
    missing=[k for k in FIELDS if not checks[k]]
    state='DISCOVERED'
    if c['screened']:state='SCREENED'
    if state=='SCREENED' and c['source_hashes']:state='EVIDENCE_PENDING'
    if state=='EVIDENCE_PENDING' and checks['identity'] and checks['provenance']:state='INDEPENDENT_REVIEW'
    if state=='INDEPENDENT_REVIEW' and len({e['reader_id']for e in reads})>=2:state='ADJUDICATION'
    if state=='ADJUDICATION' and all(checks[k]for k in FIELDS[:-1]):state='ELIGIBLE_PENDING_AUTHORIZATION'
    if state=='ELIGIBLE_PENDING_AUTHORIZATION' and not missing:state='AUTHORIZED'
    eligible=state=='AUTHORIZED' and c['purpose']=='development'
    return dict(parent_id=c['parent_id'],state=state,eligible=eligible,**checks,reader_count=len(reads),
        disagreement_or_incomplete=bool(len(reads)>=2 and not agree),reasons='|'.join(missing),
        disposition='QUARANTINED' if c['purpose']=='evidence_only' else 'AUTHORIZED' if eligible else 'WITHHELD')

def validate_rows(cases):
    need(len({safeid(c['parent_id'])for c in cases})==len(cases) and all(safeid(c['parent_id'])for c in cases),'duplicate parent')
    names={};packets=set()
    for c in cases:
        need(c['source_hashes'] and all(hashok(x) for x in c['source_hashes']) and hashok(c['graph_hash']),'invalid source')
        if c['packet_id']:
            need(c['packet_id'] not in packets and hashok(c['packet_hash']) and c['samples']>=10,'metadata-only packet')
            packets.add(c['packet_id'])
        if c['purpose']=='development':
            for n in [c['parent_id'],*c['aliases']]:
                k=safeid(n);need(k and names.setdefault(k,c['parent_id'])==c['parent_id'],'alias collision')

def replay(cases,authority,registry,receipts,forbidden=()):
    validate_rows(cases)
    by={c['parent_id']:c for c in cases}
    banned=FORBIDDEN|set(forbidden)
    need(authority not in banned,'inventory key')
    roster=check(authority,registry)
    need(roster['scope']=='OANet 0.7' and safeid(roster['custodian']),'authority')
    people=roster['people'];keys=banned|{authority};ids={safeid(roster['custodian'])}
    for name,r in people.items():
        key=r['public'];who=safeid(r['person'])
        need(name.strip() and who and who not in ids and hashok(key) and key not in keys and r['role'] in ROLES,'independent identity')
        need(all(r[k] is True for k in ('human','independent','conflict_checked')) and (r['role']!='reader' or r['blind'] is True),'role')
        keys.add(key);ids.add(who)
    prev=ZERO;history=defaultdict(list);revoked=set();seen=set();active={};prior_time=None;changes=[]
    for i,ev in enumerate(receipts):
        e=check(authority,ev)
        need(type(e['seq'])==int and e['seq']==i+1 and e['prev']==prev and e['registry']==digest(registry),'sequence')
        now=utc(e['utc']);need(prior_time is None or now>=prior_time,'receipt chronology');prior_time=now
        prev=digest(ev)
        if e['action']=='revoke':
            need(e['who'] in people and e['who'] not in revoked and e['reason'].strip(),'revocation')
            revoked.add(e['who'])
            for n in history:
                if any(x['who']==e['who']for x in history[n]):active[n]=[]
            changes.append(dict(revoked=e['who'],at=e['utc'],reason=e['reason']))
            continue
        need(e['action']=='review','action')
        n=e['parent_id'];c=by[n];who=e['who'];r=people[who];role=r['role']
        need(who not in revoked and digest(e['submission']) not in seen and e['binding']==digest(c),'revoked, repeated or stale')
        seen.add(digest(e['submission']))
        b=check(r['public'],e['submission'])
        record=dict(role=role,who=who,decision='approve',id=digest(e['submission']))
        if role=='reader':
            a=b['response']
            need(c['samples']>=10 and c['packet_id'] and a['packet_id']==c['packet_id'] and
                 a['reader_id']==who and b['packet_hash']==c['packet_hash'] and utc(a['signed_at'])<=now,'wrong spectrum')
            need(isinstance(a['features'],list) and isinstance(a['limitations'],list) and isinstance(a['alternative_explanations'],list)
                 and all(k in a for k in ('rationale','confidence','phase_assessment','velocity_consistency','helium_assessment',
                 'hydrogen_assessment','family','subtype','identity_blinded','informative')),'reader fields')
            record.update(response=a)
        else:
            need(b['who']==who and b['role']==role and b['parent_id']==n and b['binding']==digest(c) and
                 b['prior']==digest(history[n]) and utc(b['utc'])<=now and b['reason'].strip() and b['decision'] in ('approve','reject','unresolved')
                 and hashok(b['evidence']) and b['evidence']==c['receipts'].get(role),'invalid source or decision')
            record.update(decision=b['decision'],label=b.get('label',''))
        previous=evaluate(c,active.get(n,[]))
        if e.get('supersedes'):
            need(role!='reader' and b.get('supersedes')==e['supersedes'] and any(x['id']==e['supersedes'] and x['who']==who for x in active[n]),'supersession')
            active[n]=[x for x in active[n] if x['id']!=e['supersedes'] and x['role'] not in ('independent_approval','authorization')]
        history[n].append(record);active.setdefault(n,[]).append(record)
        new=evaluate(c,active[n])
        changes.append(dict(parent_id=n,previous_state=previous['state'],new_state=new['state'],evidence_hashes=c['source_hashes'],
             reviewer_ids=[who],adjudication_id=record['id'] if role=='adjudicator' else None,reason_codes=new['reasons'],
             decision_timestamp=e['utc'],signature=ev['signature'],response_id=record['id']))
    return dict(head=prev,count=len(receipts),decisions=changes,revoked=sorted(revoked),
                results=[evaluate(c,active.get(n,[])) for n,c in by.items()],history=dict(history))

def build(v,o,packets,queue,partition):
    import sqlite3
    db=sqlite3.connect((v/'decisions/evidence.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
    db.row_factory=sqlite3.Row
    claims=[dict(s)for s in db.execute('select * from claim order by id')]
    db.close()
    table(o/'identity/claims.csv.gz',claims)
    table(o/'identity/historical_labels.csv',[r for r in claims if r['kind']=='historical_label'])
    inherited=read(v/'identity/v06_census.json')
    dump(o/'identity/census.json',inherited)
    graph=partition['graph_hash']
    recs=[]
    def add(n,role,aliases,sources,packet=None,proposals=None):
        p=packet or {}
        recs.append(dict(parent_id=n,purpose=role,aliases=aliases,source_hashes=sources,screened=True,
                  facts={k:k=='provenance' for k in FIELDS},graph_hash=graph,packet_id=p.get('packet_id',''),
                  packet_hash=p.get('packet_hash',ZERO),samples=p.get('samples',0),host='',proposals=proposals or [],
                  partition_ready=False,population=False,math=False,receipts={}))
    for c in inherited:
        n=c['parent_id']
        label=[x['id']for x in claims if x['parent_id']==n]
        need(bool(label),'parent evidence')
        host=next(h for h in read(o/'hosts/register.json') if h['parent']==n)
        add(n,'evidence_only',c['aliases'],[digest(c),digest(label),digest(host)],
            next((p for p in packets if p['parent']==n),None),host['proposals'])
    for r in queue:
        extra=[sha(o/'recruitment/tier1'/(r['name']+'.zip'))] if r['tier']==1 else []
        packet=next((p for p in rows(o/'recruitment/tier1/curator.csv') if p['name']==r['name']),None) if extra else None
        if packet:packet['samples']=int(packet['samples'])
        add(r['parent_id'],'recruitment',[r['name']],[digest(r),*extra],packet)
    validate_rows(recs)
    dump(o/'eligibility/evidence.json',recs)
    table(o/'eligibility/decisions.csv',[evaluate(c) for c in recs])
    dump(o/'eligibility/journal.json',[])
    return len(claims)

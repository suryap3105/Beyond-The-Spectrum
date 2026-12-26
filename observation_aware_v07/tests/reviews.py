"""Synthetic decisions on invented cases. No real evidence is signed by this suite."""
from pathlib import Path
import sys,unittest,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine7 import *
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey as Key
from cryptography.exceptions import InvalidSignature
class Signed(unittest.TestCase):
    def setUp(self):
        self.ca=Key.generate();self.roles={r:r for r in ROLES};self.roles.update(second='reader',third='reader')
        self.keys={k:Key.generate() for k in self.roles}
        self.people={k:dict(person='expert-'+k,role=r,human=True,independent=True,conflict_checked=True,blind=True,
                     public=self.pub(v))for (k,v),r in zip(self.keys.items(),self.roles.values())}
        self.c=dict(parent_id='mock1',purpose='development',source_hashes=[digest('fixture')],facts={k:True for k in FIELDS},
                    partition_ready=True,math=True,population=True,aliases=['XX'],graph_hash=digest('fixture graph'),
                    host='NGC100',proposals=['NGC100'],packet_id='mock',packet_hash=digest('packet'),samples=42,screened=True,
                    receipts={r:digest([r,'fake']) for r in self.roles})
        self.cases=[self.c];self.events=[];self.t='2026-01-01T00:00:00Z'
        self.answer=dict(helium_assessment='present',hydrogen_assessment='absent',phase_assessment='rising',
                      velocity_consistency='consistent',confidence='high',features=[dict(wavelength=5650,interpretation='synthetic')],
                      alternative_explanations=[],limitations=[],signed_at=self.t,identity_blinded=True,informative=True,
                      family='core_collapse',subtype='Ib',rationale='fixture only')
        self.reg()
    def pub(self,k):return k.public_key().public_bytes_raw().hex()
    def reg(self):
        self.roster=signed(self.ca,dict(custodian='issuer',scope='OANet 0.7',people=self.people))
    def read(self):return replay(self.cases,self.pub(self.ca),self.roster,self.events)
    def result(self):return self.read()['results'][0]
    def reject(self):
        with self.assertRaises((ValueError,InvalidSignature,KeyError)):self.read()
    def push(self,who,decision='approve',supersedes='',rev=False,**kw):
        role=self.roles[who]
        env=dict(seq=len(self.events)+1,prev=digest(self.events[-1]) if self.events else ZERO,registry=digest(self.roster),who=who,utc=self.t)
        if rev:
            self.events.append(signed(self.ca,dict(env,action='revoke',reason='fixture')));return
        c=self.c
        if role=='reader':
            ans=dict(self.answer,reader_id=who,packet_id=c['packet_id']);ans.update(kw)
            body=dict(response=ans,packet_hash=c['packet_hash'])
        else:
            body=dict(who=who,role=role,prior=digest(self.read()['history'].get('mock1',[])),parent_id='mock1',binding=digest(c),utc=self.t,
                      evidence=c['receipts'][role],label='Ib',reason='mock',decision=decision,supersedes=supersedes)
            body.update(kw)
        self.events.append(signed(self.ca,dict(env,parent_id='mock1',action='review',binding=digest(c),
                                submission=signed(self.keys[who],body),supersedes=supersedes)))
    def full(self,skip=None):
        for k in (*BASIC,'reader','second','adjudicator',*REVIEW,'independent_approval','authorization'):
            if k!=skip:self.push(k)
    def test_progression(self):
        self.full()
        self.assertTrue(self.result()['eligible'])
        self.assertTrue(set(STATES[2:])<={x['new_state']for x in self.read()['decisions']})
    def test_revocation(self):
        self.full();self.push('second',rev=True);self.assertFalse(self.result()['eligible'])
        self.assertEqual(len(self.read()['history']['mock1']),17)
    def test_revoked_use(self):
        self.push('reader',rev=True);self.push('reader');self.reject()
    def test_supersession(self):
        self.push('host',decision='reject')
        self.push('host',supersedes=digest(self.events[0]['body']['submission']))
        self.assertTrue(self.result()['host'])
        self.assertEqual(len(self.read()['history']['mock1']),2)
    def test_late_conflict(self):
        self.full();self.push('third',subtype='Ic',helium_assessment='absent')
        self.assertFalse(self.result()['eligible']);self.assertTrue(self.result()['disagreement_or_incomplete'])
    def test_no_majority(self):
        self.push('reader');self.push('second');self.push('third',confidence='low')
        self.push('adjudicator');self.assertFalse(self.result()['spectroscopy'])
    def test_no_repeat(self):
        self.push('reader');self.push('reader');self.reject()
    def test_modified_evidence(self):
        self.full();self.c['source_hashes']=[digest('changed')];self.reject()
    def test_cross_parent_isolation(self):
        self.full();second=dict(self.c,parent_id='mock2',aliases=['YY'],packet_id='mockB')
        self.cases.append(second);before=self.result()
        second['source_hashes']=[digest('other')];self.assertEqual(before,self.result());self.assertTrue(before['eligible'])
    def test_duplicate_alias(self):
        self.cases.append(dict(self.c,parent_id='mock2',packet_id='mockB'));self.reject()
    def test_duplicate_parent(self):
        self.cases.append(dict(self.c));self.reject()
    def test_wrong_proof(self):
        self.push('probability',evidence=digest('changed'));self.reject()
    def test_altered_submission(self):
        self.push('reader');self.events[0]['body']['submission']['body']['response']['subtype']='Ic';self.reject()
    def test_oversight(self):
        self.push('reader');self.push('second');self.push('adjudicator',label='Ic')
        self.assertFalse(self.result()['spectroscopy'])
    def test_unblinded(self):
        self.people['reader']['blind']=False;self.reg();self.reject()
    def test_custodian(self):
        self.people['host']['public']=self.pub(self.ca);self.reg();self.reject()
    def test_duplicate_key(self):
        self.people['second']['public']=self.pub(self.keys['reader']);self.reg();self.reject()
    def test_duplicate_person(self):
        self.people['reader']['person']='EXPERT.Second';self.reg();self.reject()
    def test_stale_graph(self):
        self.push('host');self.c['graph_hash']=digest('changed');self.reject()
    def test_placeholder(self):
        self.c['host']='singleton-102';self.c['proposals']=['singleton-102'];self.full();self.assertFalse(self.result()['eligible'])
    def test_metadata_only(self):
        self.c['samples']=0;self.push('reader');self.reject()
    def test_chain_gap(self):
        self.push('reader');self.push('second');self.events.pop(0);self.reject()
    def test_local_signer(self):
        self.people['second']['public']=next(iter(FORBIDDEN));self.reg();self.reject()
for role in (*BASIC,*REVIEW,'reader','second','adjudicator','independent_approval','authorization'):
    def test(self,role=role):self.full(role);self.assertFalse(self.result()['eligible'])
    setattr(Signed,'test_no_'+role,test)
for k,v in dict(population=False,math=False,host='',partition_ready=False,purpose='evidence_only').items():
    def test(self,k=k,v=v):self.c[k]=v;self.full();self.assertFalse(self.result()['eligible'])
    setattr(Signed,'test_gate_'+k,test)
for k,v in dict(identity_blinded=False,features=[],informative=False,alternative_explanations=['IIb'],confidence='low',phase_assessment=None,
                velocity_consistency=None,helium_assessment='uncertain',hydrogen_assessment='present',subtype='Ib/c').items():
    def test(self,k=k,v=v):
        self.push('reader');self.push('second',**{k:v});self.push('adjudicator')
        self.assertFalse(self.result()['spectroscopy'])
    setattr(Signed,'test_reader_'+k,test)
if __name__=='__main__':unittest.main()

from evidence.common import *
from eligibility.authorization import freeze_submission,read_submission,verify
from eligibility.review_checks import statistics,host
from spectral_review.prepare_packets import form
import subprocess,unittest,tempfile,copy

class Signed(unittest.TestCase):
    def setUp(self):
        self.p=next((ROOT/'products/reader_packets').glob('*.zip'))
        a=form(self.p.stem)
        a.update(reviewer_id='test-only',review_id='trial',classification='INDETERMINATE',confidence='LOW',
                 previous_exposure_declaration='not_previously_reviewed',conflict_declaration='none_declared',
                 phase_sufficient=False,host_contamination='UNKNOWN',hydrogen_evidence='UNKNOWN',
                 atmospheric_contamination='UNKNOWN',abstention_reason='test',rationale='fixture')
        for f in a['features'].values():f.update(detected=False,quality='INSUFFICIENT')
        body=dict(role='spectral_reader',subject=self.p.stem,scope=sha(self.p),reviewer='test-only',release=REL,
            response=a,reason='synthetic test',signed_at_utc='2026-01-01T00:00:00Z',evidence_ids=['test'])
        program="""from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import base64,sys,json
k=Ed25519PrivateKey.generate()
print(json.dumps([k.public_key().public_bytes_raw().hex(),base64.b64encode(k.sign(sys.stdin.buffer.read())).decode()]))"""
        pub,sig=json.loads(subprocess.check_output([str(SIG),'-I','-B','-c',program],input=encode(body).encode()))
        self.e=dict(body=body,signature=sig)
        self.r={'test-only':dict(active=True,role='spectral_reader',public_key=pub)}
    def test_one_write(self):
        with tempfile.TemporaryDirectory() as d:
            v=Path(d)
            self.assertEqual(freeze_submission(v,self.e,self.r,self.p),'REVIEW_RECEIVED')
            self.assertRaises(FileExistsError,freeze_submission,v,self.e,self.r,self.p)
            answer=read_submission(next(v.glob('*.dpapi')),self.r,self.p)
            self.assertEqual(answer['classification'],'INDETERMINATE')
    def test_signature_tamper(self):
        self.e['body']['response']['confidence']='HIGH'
        self.assertRaisesRegex(ValueError,'invalid signature',verify,self.e,self.r,'spectral_reader',self.p.stem,sha(self.p))
    def test_missing_external(self):
        self.assertEqual(statistics({},self.r,'G','P'),'PENDING')
        self.assertRaises(ValueError,host,self.e,'x','s',self.r,['H'])

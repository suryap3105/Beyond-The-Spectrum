"""Synthetic, temporary reviewers only. Never write into the real decision store."""
from ledger import *
from cryptography.exceptions import InvalidSignature
import unittest,tempfile,copy
NOW="2026-01-01T00:00:00+00:00"

class Workflow(unittest.TestCase):
    def setUp(self):
        self.events=[];self.keys={};self.trust={}
        for stage in (*ROLES,"reader2","reader3"):
            key=Ed25519PrivateKey.generate()
            self.keys[stage]=key
            self.trust[stage]=dict(role="spectral" if stage.startswith("reader") else stage,
                                   public_key=public(key),independence_verified=True)
        self.c=dict(case="test",parent="fixture1",cohort="development",window="train",prior_clear=True,
            identity_evidence="d"*64,spectrum_present=True,packet_sha256="c"*64,host_keys=["X","Y"],
            canonical_host="NGC 45",photometry_compatible=True,phase_verified=True,
            receipts={k:digest(k) for k in ROLES if k!="spectral"})
        self.a=dict(family="core_collapse",hydrogen="absent",helium="present",subtype="Ib",phase="rising",
                    informative="yes",confidence="high",alternatives="none",rationale="synthetic review")

    def submit(self,reader,**change):
        census=getattr(self,"census",[self.c])
        records,head=review_log(self.events,self.trust,census)
        role=self.trust[reader]["role"]
        form=self.a.copy() if role=="spectral" else dict(decision="approve",receipt_sha256=digest(role),rationale="fixture")
        form.update(change)
        body=dict(case="test",reader=reader,stage=role,utc=NOW,answers=form,
                  evidence_sha256=binding(self.c,role,records["test"],digest(census)))
        self.events.append(dict(seq=len(self.events)+1,prev=head,signed=signed(body,self.keys[reader])))

    def current(self):
        return evaluate([self.c],self.events,self.trust)["rows"][0]

    def complete(self):
        for reader in ["identity","spectral","reader2","host","photometry","independent","release"]:
            self.submit(reader)

    def test_sequence(self):
        self.assertEqual(self.current()["state"],"screened")
        for r,state in zip(["identity","spectral","reader2","host","photometry","independent","release"],[1,1,2,3,4,5,6]):
            self.submit(r)
            self.assertEqual(self.current()["state"],STATES[state])
        self.assertTrue(self.current()["eligible"])

    def test_disagreement(self):
        self.complete()
        self.submit("reader3",subtype="Ic",helium="absent")
        r=self.current()
        self.assertIsNone(r["label"])
        self.assertEqual(r["state"],"identity_verified")
        self.assertEqual(r["decisions"],8)

    def test_single_reader_repetition(self):
        self.submit("spectral")
        self.submit("spectral",rationale="second look")
        self.assertIsNone(self.current()["label"])

    def test_low_confidence_or_unresolved(self):
        for kwargs in [dict(informative="no"),dict(confidence="low"),dict(phase="unknown"),dict(alternatives="IIb"),
                       dict(helium="uncertain"),dict(subtype="Ib_c")]:
            self.events=[]
            self.submit("spectral",**kwargs);self.submit("reader2",**kwargs)
            self.assertIsNone(self.current()["label"])

    def test_quarantine_and_photometry(self):
        self.c["cohort"]="quarantine";self.complete()
        self.assertFalse(self.current()["eligible"])
        self.events=[];self.c["cohort"]="development";self.c["photometry_compatible"]=False;self.complete()
        self.assertEqual(self.current()["state"],"host_reviewed")
        self.events=[];self.c["photometry_compatible"]=True;self.c["phase_verified"]=False;self.complete()
        self.assertEqual(self.current()["state"],"host_reviewed")

    def test_alias_collision_and_unresolved(self):
        self.complete()
        other=dict(self.c,case="two",parent="fixture2",canonical_host="Y",host_keys=["Z"])
        third=dict(self.c,case="three",parent="fixture3",window="cal",canonical_host="Z",host_keys=[])
        self.census=[self.c,other,third]
        with self.assertRaisesRegex(ValueError,"stale evidence"):
            evaluate(self.census,self.events,self.trust)
        self.events=[];self.complete()
        result=evaluate(self.census,self.events,self.trust)
        del self.census
        self.assertTrue(all(o["collision"] for o in result["rows"]))
        self.assertFalse(result["rows"][0]["eligible"])
        self.events=[];self.c.update(canonical_host="",host_keys=[])
        self.complete()
        self.assertTrue(self.current()["unknown"])
        self.assertEqual(self.current()["state"],"label_reviewed")

    def test_unknown_role_or_duplicated_key(self):
        self.submit("spectral")
        self.trust["reader2"]["public_key"]=self.trust["spectral"]["public_key"]
        with self.assertRaises(ValueError):self.current()
        self.trust.pop("reader2")
        self.trust["spectral"]["independence_verified"]=False
        with self.assertRaises(ValueError):self.current()

    def test_tamper_reorder_stale(self):
        self.complete()
        self.events[1]["signed"]["body"]["answers"]["subtype"]="Ic"
        with self.assertRaises(InvalidSignature):self.current()
        self.events[1]["signed"]["body"]["answers"]["subtype"]="Ib"
        self.events[2]["prev"]=ZERO
        with self.assertRaises(ValueError):self.current()
        self.events=[];self.submit("spectral");self.c["packet_sha256"]="b"*64
        with self.assertRaises(ValueError):self.current()

    def test_inputs_cannot_accept_predictions(self):
        self.c["score"]=.9
        with self.assertRaises(ValueError):self.current()
        self.c.pop("score");self.submit("spectral",prediction=0.98)
        with self.assertRaises(ValueError):self.current()

    def test_approval_order(self):
        self.submit("independent");self.submit("release")
        for k in ["identity","spectral","reader2","host","photometry"]:self.submit(k)
        self.assertFalse(self.current()["eligible"])

    def test_receipt_binding_and_duplicate_parent(self):
        self.submit("host",receipt_sha256="f"*64)
        with self.assertRaises(ValueError):self.current()
        with self.assertRaises(ValueError):evaluate([self.c,dict(self.c,case="other")],[],self.trust)

    def test_gap_and_preservation(self):
        self.submit("spectral");item=self.events[0]["signed"]
        self.c["spectrum_present"]=False
        with self.assertRaises(ValueError):self.current()
        self.c["spectrum_present"]=True
        with tempfile.TemporaryDirectory() as tmp:
            result=append(tmp,item,self.trust,[self.c])
            self.assertEqual(result["decisions"],1)
            with self.assertRaises(ValueError):append(tmp,item,self.trust,[self.c])
            self.assertEqual(len(list(Path(tmp).glob("*.json"))),1)

    def test_unknown_host_placeholders(self):
        for placeholder in ["missing","unverified","ambiguous","pending","hostless","-1","N/A"]:
            self.c["canonical_host"]=placeholder
            self.assertTrue(membership([self.c])["test"]["unknown"])

    def test_reader_round_trip(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            # No real event or release journal is used, even for the signature test.
            root=Path(tmp)
            folder=root/"test";folder.mkdir()
            put(folder/"metadata.json",{"case":"test","status":"spectrum available"})
            (folder/"spectrum.csv").write_bytes(b"synthetic")
            (folder/"index.html").write_bytes(b"test")
            files={f.name:hash_file(f) for f in folder.iterdir()}
            self.c["packet_sha256"]=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
            put(root/"form",dict(case="test",stage="spectral",answers=self.a))
            (root/"key").write_bytes(self.keys["spectral"].private_bytes(serialization.Encoding.PEM,
                     serialization.PrivateFormat.PKCS8,serialization.BestAvailableEncryption(b"test")))
            with patch("getpass.getpass",return_value="test"):
                sign_response(root/"form",folder,"spectral",root/"key",root/"reply")
                r=append(root/"journal",load(root/"reply"),self.trust,[self.c])
                self.assertEqual(r["decisions"],1)
                (folder/"spectrum.csv").write_bytes(b"changed")
                sign_response(root/"form",folder,"spectral",root/"key",root/"changed")
                with self.assertRaisesRegex(ValueError,"stale evidence"):
                    append(root/"journal",load(root/"changed"),self.trust,[self.c])
                self.assertEqual(len(list((root/"journal").glob("*.json"))),1)

    def test_real_inventory(self):
        verify(D/"ledger")
        r=load(D/"ledger/snapshot.json")["body"]["result"]
        self.assertEqual(len(r["rows"]),28)
        self.assertTrue(all(x["state"]=="screened" and x["unknown"] and not x["eligible"] for x in r["rows"]))
        self.assertEqual(r["decisions"],0)

if __name__=="__main__":unittest.main(verbosity=2)

"""Synthetic test decisions only. No signature from this suite is over a real parent."""
from pathlib import Path
import sys,unittest,copy
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D),str(D/"decisions")]
from engine6 import *
import cryptography.exceptions as cx

class Journal(unittest.TestCase):
    def setUp(self):
        self.ca=Ed25519PrivateKey.generate()
        self.roles={**{r:r for r in ROLES},"peer":"spectral","third":"spectral"}
        self.keys={i:Ed25519PrivateKey.generate() for i in self.roles}
        self.people={i:dict(person_id=i,public_key=old.public(self.keys[i]),role=r,human=True,conflict_checked=True,independent=True,blind=True)
                     for i,r in self.roles.items()}
        self.c=dict(case="fixture",parent="synthetic",packet=digest("fixture"),spectrum=True,canonical_host="galaxy",proposals=["galaxy"],
                    intended_use="development",prior_clear=True,host_verified=True,collision=False,native_calibrated=True,
                    phase=True,partition_verified=True,provenance=True,receipts={r:digest(["test",r]) for r in ROLES})
        self.ctx=dict(purpose="development",regime="same",locked_regime="same",stable=True,statistics=True,
                      recruitment=True,parents=[self.c],source="synthetic")
        self.events=[];self.history=[]
        self.read=dict(family="core_collapse",subtype="Ib",hydrogen="absent",helium="present",phase="rising",confidence="high",
                       informative="yes",alternatives="none",rationale="fabricated test fixture")
    def register(self):
        self.reg=old.signed(dict(scope="0.6 human review",cohort=digest(self.ctx),custodian="issuer",people=self.people),self.ca)
    def push(self,name,**kwargs):
        if not hasattr(self,"reg"):self.register()
        role=self.roles[name]
        if role=="spectral":
            a=self.read.copy();binding=self.c["packet"]
        else:
            a=dict(decision="approve",receipt_sha256=self.c["receipts"][role],rationale="fixture")
            binding=digest([digest(self.ctx),self.c,self.history])
        a.update(kwargs)
        response=dict(case="fixture",stage=role,reader=name,answers=a,evidence_sha256=binding,
                      utc="2026-01-01T00:00:%02d+00:00"%len(self.history))
        body=dict(seq=len(self.events)+1,prev=digest(self.events[-1]) if self.events else old.ZERO,
                  cohort=digest(self.ctx),response=old.signed(response,self.keys[name]),registry=digest(self.reg))
        self.events.append(old.signed(body,self.ca));self.history.append(response)
    def complete(self,skip=None):
        for k in ("identity","spectral","peer",*ROLES[2:]):
            if k!=skip:self.push(k)
    def row(self):
        if not hasattr(self,"reg"):self.register()
        return apply(self.ctx,self.events,self.reg,old.public(self.ca))["results"][0]
    def reject(self):
        with self.assertRaises((ValueError,KeyError,cx.InvalidSignature)):self.row()
    def test_positive_sequence(self):
        seq=["screened","identity_verified","identity_verified","identity_verified","label_reviewed","host_reviewed","host_reviewed",
             "photometry_reviewed","photometry_reviewed","photometry_reviewed","photometry_reviewed","independent_approved","eligible"]
        states=[self.row()["state"]]
        for k in ("identity","spectral","peer",*ROLES[2:]):self.push(k);states.append(self.row()["state"])
        self.assertEqual(states,seq)
    def test_duplicate_key(self):
        self.people["peer"]["public_key"]=self.people["spectral"]["public_key"];self.reject()
    def test_duplicate_person(self):
        self.people["peer"]["person_id"]=" SPECTRAL ";self.reject()
    def test_custodian_person(self):
        self.people["peer"]["person_id"]="issuer";self.reject()
    def test_custodian_key(self):
        self.people["peer"]["public_key"]=old.public(self.ca);self.reject()
    def test_empty_custodian(self):
        self.register();self.reg=old.signed(dict(self.reg["body"],custodian=" "),self.ca);self.reject()
    def test_boolean_sequence(self):
        self.push("identity");self.events[0]=old.signed(dict(self.events[0]["body"],seq=True),self.ca);self.reject()
    def test_old_inventory_key(self):
        self.people["peer"]["public_key"]=ANCHORS[V];self.reject()
    def test_tampered_registry(self):
        self.register();self.reg["body"]["custodian"]="another";self.reject()
    def test_changed_case(self):
        self.complete();self.c["parent"]="other";self.reject()
    def test_changed_file(self):
        self.complete();self.ctx["source"]="new";self.reject()
    def test_changed_spectrum(self):
        self.complete();self.c["packet"]=digest("changed");self.reject()
    def test_altered_answer(self):
        self.complete();self.events[1]["body"]["response"]["body"]["answers"]["subtype"]="Ic";self.reject()
    def test_copied_receipt(self):
        self.complete();self.events.append(self.events[-1]);self.reject()
    def test_reordered(self):
        self.complete();self.events.reverse();self.reject()
    def test_missing_event(self):
        self.complete();self.events.pop(4);self.reject()
    def test_duplicate_parent(self):
        self.ctx["parents"].append(dict(self.c,case="fake2"));self.reject()
    def test_stale_independence(self):
        self.complete();self.push("host");self.assertFalse(self.row()["eligible"])
    def test_future_collision(self):
        self.complete();self.c["collision"]=True;self.reject()
    def test_evidence_mismatch(self):
        self.push("host",receipt_sha256=digest("bad"));self.reject()
    def test_empty_release(self):
        self.push("release",rationale="");self.reject()
    def test_fake_singleton(self):
        self.c.update(canonical_host="singleton",proposals=["singleton"]);self.complete();self.assertFalse(self.row()["eligible"])
    def test_changed_claim_new_signature(self):
        self.complete();self.push("third",subtype="Ic",helium="absent");self.assertFalse(self.row()["label"])
    def test_repeat_own_vote(self):
        self.push("spectral");self.push("spectral");self.push("adjudication");self.assertFalse(self.row()["label"])
    def test_absent_packet(self):
        self.c["spectrum"]=False;self.push("peer");self.reject()
    def test_placeholder_with_metadata(self):
        self.c.update(spectrum=False,packet=digest("metadata-only"))
        self.push("spectral");self.reject()
    def test_missing_packet_with_positive_flag(self):
        self.c.update(spectrum=True,packet=old.ZERO)
        self.push("spectral");self.reject()
    def test_stage_rejection_lingers(self):
        self.push("identity",decision="reject");self.complete();self.assertFalse(self.row()["eligible"])

def permute(name,fn):
    setattr(Journal,"test_"+name,fn)
for field in ("human","blind","independent","conflict_checked"):
    def test(self,k=field):
        self.people["peer"][k]=False;self.reject()
    permute("authority_"+field,test)
for skip in (*ROLES,"peer"):
    def test(self,s=skip):
        self.complete(s);self.assertFalse(self.row()["eligible"])
    permute("missing_"+skip,test)
for k,value in dict(prior_clear=False,phase=False,native_calibrated=False,collision=True,partition_verified=False,canonical_host="",
                    host_verified=False,provenance=False,intended_use="quarantine").items():
    def test(self,k=k,v=value):
        self.c[k]=v;self.complete();self.assertFalse(self.row()["eligible"])
    permute("blocked_"+k,test)
for k,value in dict(stable=False,statistics=False,recruitment=False,regime="drift",purpose="quarantine").items():
    def test(self,k=k,v=value):
        self.ctx[k]=v;self.complete();self.assertFalse(self.row()["eligible"])
    permute("cohort_"+k,test)
for k,value in dict(phase="unknown",family="uncertain",subtype="Ib_c",informative="no",confidence="low",
                    hydrogen="uncertain",helium="absent",alternatives="IIb").items():
    def test(self,k=k,v=value):
        self.push("spectral");self.push("peer",**{k:v});self.push("adjudication");self.assertFalse(self.row()["label"])
    permute("ambiguous_"+k,test)
if __name__=="__main__":unittest.main()

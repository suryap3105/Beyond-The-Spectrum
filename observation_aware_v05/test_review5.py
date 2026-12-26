from review5 import *
from sign_reader import sign_response
import tempfile,unittest,shutil
from unittest.mock import patch
from cryptography.exceptions import InvalidSignature

class Intake(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.census=load(L/"census.json")
        self.c=next(c for c in self.census if c["parent"]=="PS1-14qg")
        self.ca=Ed25519PrivateKey.generate()
        self.keys=[Ed25519PrivateKey.generate() for _ in range(3)]
        self.reg=dict(scope="independent spectral intake",census_sha256=digest(self.census),
            reviewers={str(i):dict(person_id=str(i),public_key=public(k),role="spectral",
                       independence_verified=True,blind_verified=True,conflict_checked=True) for i,k in enumerate(self.keys)})
    def test_inventory(self):
        self.assertEqual(verify(),self.census)
        self.assertEqual(len(self.census),len({c["parent"] for c in self.census}))
        self.assertEqual(sum(c["spectrum_present"] for c in self.census),4)
        self.assertEqual(load(L/"decisions.json"),[])
        self.assertEqual(load(L/"gates.json")["eligible"],0)
        self.assertTrue(all(c["cohort"]=="quarantine" and not c["canonical_host"] for c in self.census))
    def test_duplicate_person(self):
        self.reg["reviewers"]["1"]["person_id"]=" 0 "
        with self.assertRaises(ValueError):self.trust()
    def trust(self):return validate_registry(signed(self.reg,self.ca),public(self.ca),self.census)
    def test_authority(self):
        with self.assertRaises(ValueError):
            validate_registry(load(L/"registry.json"),load(L/"public_key.json")["public_key"],self.census)
        self.reg["reviewers"]["1"]["public_key"]=public(self.ca)
        with self.assertRaises(ValueError):self.trust()
    def test_signature(self):
        envelope=signed(self.reg,self.ca)
        envelope["body"]["scope"]="changed"
        with self.assertRaises(InvalidSignature):validate_registry(envelope,public(self.ca),self.census)
    def test_stale_or_unblinded(self):
        self.reg["reviewers"]["2"]["blind_verified"]=False
        with self.assertRaises(ValueError):self.trust()
        self.reg["reviewers"]["2"]["blind_verified"]=True
        self.census[0]["host_keys"]=[]
        with self.assertRaises(ValueError):self.trust()
    def response(self,i,folder=None):
        # No test signature is issued against real content. Use a synthetic folder and synthetic census.
        a=dict(family="core_collapse",hydrogen="absent",helium="present",subtype="Ib",phase="rising",
               informative="yes",confidence="high",alternatives="none",rationale="fixture only")
        if i==2:a.update(subtype="Ic",helium="absent")
        form=self.root/f"{i}.form";dest=self.root/f"{i}.reply";pem=self.root/f"{i}.key"
        put(form,dict(case=folder.name,stage="spectral",answers=a))
        pem.write_bytes(self.keys[i].private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                                                  serialization.BestAvailableEncryption(b"fixture")))
        with patch("getpass.getpass",return_value="fixture"):sign_response(form,folder,str(i),pem,dest)
        return load(dest)
    def fixture(self):
        folder=self.root/"synthetic";folder.mkdir()
        put(folder/"metadata.json",dict(case="synthetic",status="spectrum available"))
        (folder/"spectrum.csv").write_bytes(b"fixture");(folder/"index.html").write_bytes(b"fixture")
        h=hashlib.sha256(json.dumps({f.name:sha(f) for f in folder.iterdir()},sort_keys=True).encode()).hexdigest()
        self.census=[dict(self.c,case="synthetic",parent="fixture",packet_sha256=h)]
        self.reg["census_sha256"]=digest(self.census)
        return folder
    def test_disagreement_and_hold(self):
        folder=self.fixture();reg=signed(self.reg,self.ca)
        with patch("review5.verify",return_value=self.census):
            for i in range(3):
                res=journal(self.root/"journal",reg,public(self.ca),self.response(i,folder))
                self.assertEqual(res["decisions"],i+1)
                self.assertEqual(res["rows"][0]["label"],"Ib" if i==1 else None)
                self.assertEqual(res["rows"][0]["state"],"screened")
            self.assertEqual(journal(self.root/"journal",reg,public(self.ca)),res)
            self.assertFalse(gates(res)["training"])
    def test_changed_packet(self):
        folder=self.fixture()
        (folder/"spectrum.csv").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError,"stale evidence"):
            append(self.root/"test",self.response(0,folder),self.trust(),self.census)
    def test_missing_spectrum(self):
        folder=self.fixture()
        (folder/"metadata.json").write_text('{"case":"synthetic","status":"missing"}')
        with self.assertRaises(ValueError):self.response(0,folder)
if __name__=="__main__":unittest.main(verbosity=2)

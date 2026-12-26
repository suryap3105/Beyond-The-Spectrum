"""Integrity failures must stop verification even without any raw data."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from spectral.verify import rows,check_redshifts
from audit.quantum import states,quantum_fit,explain,N
from audit.paths import trajectory
from sklearn.ensemble import ExtraTreesClassifier

class TestAudit(unittest.TestCase):
    def setUp(self):
        self.a,self.s,self.m=map(rows,['archive','sage','matches'])
    def test_reference(self):
        check_redshifts(self.a,self.s,self.m)
    def test_missing_alt(self):
        with self.assertRaises(AssertionError):
            check_redshifts(self.a,[r for r in self.s if r['redshift_source']=='archive'],
                             [r for r in self.m if r['primary_z']=='True'])
    def test_wrong_z(self):
        self.s[-1]['z']='0.01'
        with self.assertRaises(AssertionError):
            check_redshifts(self.a,self.s,self.m)
    def test_missing_setting(self):
        self.m.remove(next(x for x in self.m if x['primary_z']=='False'))
        with self.assertRaises(AssertionError):
            check_redshifts(self.a,self.s,self.m)
    def test_duplicate_setting(self):
        self.m[4]=self.m[3].copy()
        with self.assertRaises(AssertionError):
            check_redshifts(self.a,self.s,self.m)
    def test_wrong_verdict(self):
        self.m[3]['direction']='Ibc'
        with self.assertRaises(AssertionError):
            check_redshifts(self.a,self.s,self.m)
    def test_path(self):
        x=np.random.default_rng(1).normal(size=(60,7)).astype('float32')
        m=ExtraTreesClassifier(n_estimators=8,random_state=13).fit(x,np.where(x[:,0]>.4,'Ibc','II'))
        baseline,changes=trajectory(m,x)
        np.testing.assert_allclose(baseline+changes.sum(1),m.predict_proba(x)[:,list(m.classes_).index('Ibc')],atol=1e-12)
    def test_circuit_independent_dense(self):
        x=np.random.default_rng(90).normal(size=(1,N,2))
        def rot(t):
            c,s=np.cos(t/2),np.sin(t/2)
            return np.array([[c,-s],[s,c]])
        def layer(angles):
            m=np.eye(1)
            for theta in angles: m=np.kron(rot(theta),m)
            return m
        phase=[]
        for i in range(2**N):
            b=format(i,'06b')
            pairs=sum(b[j-1]==b[j]=='1' for j in range(N))
            phase.append((-1)**pairs*np.exp(1j*np.pi/4*b.count('1')))
        expected=layer(x[0,:,1])@(phase*layer(x[0,:,0]+np.pi/2)[:,0])
        np.testing.assert_allclose(states(x)[0],expected,atol=1e-12)
        self.assertFalse(np.allclose(states(x),states(x,False)))
    def test_shapley(self):
        z=np.ones((2,N,2))
        a,b,v=explain(lambda x: 1.+x[:,0,0]+x[:,0,1]*x[:,1,1],z)
        np.testing.assert_allclose(v[0],[1.5,.5,0,0,0,0],atol=1e-12)
        np.testing.assert_allclose(a+v.sum(1),b)
    def test_kernel(self):
        r=np.random.default_rng(89)
        x=r.normal(size=(10,N,2))
        f,a=quantum_fit(x,r.random(10),True)
        K=abs(a@a.conj().T)**2
        self.assertGreaterEqual(np.linalg.eigvalsh(K)[0],-1e-10)
        np.testing.assert_allclose(K.diagonal(),1.,atol=1e-12)
        self.assertTrue(np.isfinite(f(x)).all())
if __name__=='__main__': unittest.main()

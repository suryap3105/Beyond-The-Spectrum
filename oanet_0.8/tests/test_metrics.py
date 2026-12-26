import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import run
from metrics import *
from sklearn.metrics import roc_auc_score, average_precision_score

class Metrics(unittest.TestCase):
    def test_wilson(self):
        np.testing.assert_allclose(wilson(0,1),[0,3.841458820694124/(1+3.841458820694124)])
        np.testing.assert_allclose(wilson(5,10),[.2365930905,.7634069095],atol=1e-9)
        self.assertTrue(np.isnan(wilson(0,0)[0]))
        with self.assertRaises(ValueError): wilson(2,1)
    def test_manual_rank(self):
        y=[1,0,1,0]
        for k,expected in [("AP",(1+2/3)/2),("AUC",3/4),("pAUC",.5*(1+(.5*CAP-.5*CAP**2)/(CAP-.5*CAP**2)))]:
            self.assertAlmostEqual(boot(y,[4,3,2,1],k,n=20)[0],expected)
    def test_ties(self):
        for kind in ("AP","AUC","pAUC"):
            self.assertAlmostEqual(boot([1,0],[.1,.1],kind,n=5)[0],.5)
    def test_weighted_tied_blocks(self):
        y=np.array([1,0,0,1,1,0,0])
        s=np.array([2,2,3,0,2,1,0])
        w=np.array([[1,2,0,2,1,0,1]])
        for kind,f in [("AP",average_precision_score),("AUC",roc_auc_score),("pAUC",roc_auc_score)]:
            self.assertAlmostEqual(ranks(y,s,w,kind)[0],f(y,s,sample_weight=w[0],**({"max_fpr":CAP} if kind=="pAUC" else {})))
    def test_pairing(self):
        a=boot([0,1,0,1],[.1,.4,.2,.3])
        b=boot([0,1,0,1],[.1,.4,.2,.3])
        np.testing.assert_array_equal(a,b)
        self.assertGreater(np.isfinite(a).sum(),1000)
        np.testing.assert_array_equal(interval(a-b),[0,0])
    def test_newcombe(self):
        l,u=newcombe(5,10,5,10)
        self.assertAlmostEqual(l,-u)
        self.assertLess(l,0)

if __name__=="__main__":
    with run(0,"0.3"):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Metrics))
        if not result.wasSuccessful():raise RuntimeError("Metrics tests failed")

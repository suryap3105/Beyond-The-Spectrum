import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from heldout_tables import *
from error_atlas import create
import tempfile
class Reporting(unittest.TestCase):
    def test_cached_predictions(self):
        a=pd.DataFrame(dict(parent=["toy"+str(i) for i in range(24)],y=[1,0,0]*8,supported=True,strict_exact=True))
        for tag in ["baseline","final","H","B"]:
            a[tag]=[.8,.5,.3]*8
            a[tag+"_prob"]=a[tag] if tag!="final" else a.y
            a[tag+"_call"]=a[tag]>.6
        m,o,b,c=tables(a)
        d=m[m.group.eq("primary")&m.arm.eq("final")&m.comparison.eq("minus_baseline")].set_index("metric")
        self.assertEqual(d.at["AP","value"],0.)
        self.assertLess(d.at["Brier","high"],0.)
        self.assertEqual(c.max_delta.max(),0.)
        self.assertEqual(o.FP.sum(),0)
    def test_error_ledger(self):
        z=pd.DataFrame(dict(parent=["fixture1","fixture2"],y=[1,0],family=["Ibc","II"],type=["SN Ic","SN II"],
              final_call=[False,True],n=2,trigger=50000.,final_prob=[.3,.8],span=1.,peak_mag=18.,redshift=np.nan))
        v=pd.DataFrame(dict(parent=["fixture1"]*2+["fixture2"]*2,mjd=[50000.,50001.]*2,flux=[2.,1.]*2,sigma=.3,band=[0,1]*2))
        with tempfile.TemporaryDirectory(dir="runs/tmp") as tmp:
            e,_,_=create(z,v,Path(tmp)/"fixture.pdf")
            self.assertEqual(set(e.error),{"miss","false call"})
    def test_one_class(self):
        a=pd.DataFrame(dict(parent=list("abcd"),y=0,A=.2,B=.1,A_prob=.2,B_prob=.1,A_call=False,B_call=False))
        m,_=comparison(a,["A","B"],"A","single")
        self.assertTrue(m[m.metric.eq("AP")].value.isna().all())
if __name__=="__main__":
    with run("verification","toy-report"):
        if not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Reporting)).wasSuccessful():raise ValueError("fixture failed")

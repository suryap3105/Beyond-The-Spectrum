import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import run
from protocol import *
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from metrics import CAP, boot

def sample():
    a=pd.DataFrame(dict(parent=list("abcdefghi"),oid=list("ABCDEFGHI"),peak_year=[2018,2018,2019,2020,2023,2024,2024,2025,2026],
                family=["Ia","II","II","Ibc","Ia","Ibc","II","Ia","Ibc"],tns_match=True,
                unmatched_exact=[False,True,True,True,True,True,False,True,True]))
    a["mjd"]=a.peak_year.map(before)+100
    a.loc[1,"mjd"]=before(2019)
    return pd.concat([a,a.assign(mjd=a.mjd+1)],ignore_index=True)

class Protocol(unittest.TestCase):
    def test_identity_and_embargo(self):
        q=sample()
        d,f=split_plan(q)
        self.assertEqual(list(d),list("ABCDE"))
        self.assertEqual(list(f),list("FH"))
        train=q[q.oid.isin(d)]
        folds=list(rolling(train))
        self.assertEqual([k[0] for k in folds],[2019,2020,2023])
        self.assertEqual(list(folds[0][3]),["b"])
        self.assertEqual(list(folds[0][1]),["a"])
        seen=set()
        for yr,fit,val,purge in folds:
            self.assertFalse(set(fit)&set(val))
            self.assertFalse(seen&set(val))
            self.assertLess(train.loc[train.parent.isin(fit),"mjd"].max(),before(yr))
            seen.update(val)
        self.assertEqual(seen,set("cde"))
        with self.assertRaises(ValueError):list(rolling(q))
    def test_alias(self):
        q=sample()
        q.loc[0,"parent"]="h"
        with self.assertRaises(ValueError):split_plan(q)
        q=sample()
        q.loc[0,"peak_year"]=2019
        with self.assertRaises(ValueError):split_plan(q)
    def test_operating(self):
        y,s=check([1,0,0,1,0],[.9,.8,.7,.6,.5])
        a=operating(y,s,np.ones((1,5)))
        self.assertEqual(a["R_at_P50_counts"],(2,2))
        self.assertEqual(a["P_at_R50_counts"],(1,1))
        self.assertEqual(cutoff(y,s),.6)
        self.assertEqual(cutoff([0,1,0],[1,1,1]),np.inf)
        self.assertEqual(cutoff([1,0,1],[.9,.8,.8]),.8)
    def test_sklearn(self):
        rng=np.random.default_rng(42)
        for _ in range(12):
            y=np.tile([0,1,0],10)
            s=np.round(rng.random(size=30),1)
            w=rng.integers(0,4,size=(4,len(y)))
            m=moments(y,s,w)
            for i,z in enumerate(w):
                self.assertAlmostEqual(m["AP"][i],average_precision_score(y,s,sample_weight=z))
                self.assertAlmostEqual(m["pAUC"][i],roc_auc_score(y,s,sample_weight=z,max_fpr=CAP))
                self.assertAlmostEqual(m["Brier"][i],brier_score_loss(y,s,sample_weight=z))
    def test_calibration(self):
        a=reliability([0,1,1,0],[0,.1,.99,1])
        self.assertEqual(list(a.n),[1,1,0,0,0,0,0,0,0,2])
        self.assertTrue(np.isnan(a.observed.iloc[2]))
        self.assertEqual(a.observed.iloc[9],.5)
        b=calls([0,0,1,1],[0,1,1,1])
        self.assertEqual((b["TP"],b["TN"],b["FP"],b["FN"]),(2,1,1,0))
        self.assertTrue(np.isnan(calls([1,0],[0,0])["precision"]))
    def test_paired(self):
        t=pd.DataFrame(dict(parent=np.arange(24),y=[0,1]*12,m=[.1,.7,.3]*8,n=[.1,.7,.3]*8))
        a=paired(t,"m")
        row=a[(a.metric=="AP")&(a.comparison=="minus_m")].iloc[0]
        self.assertEqual((row.low,row.high,row.value),(0,0,0))
        base=a[(a.arm=="m")&(a.metric=="AP")].iloc[0]
        np.testing.assert_allclose([base.low,base.high],interval(boot(t.y,t.m)[1:]))
        pd.testing.assert_frame_equal(a,paired(t.iloc[::-1],"m"))
        with self.assertRaises(ValueError):paired(pd.concat([t,t]),"m")
        with self.assertRaises(ValueError):paired(t.assign(n=np.nan),"m")
    def test_undefined(self):
        q=pd.DataFrame(dict(parent=list("abc"),y=0,m=[0,.1,.1]))
        t=paired(q,"m")
        self.assertTrue(np.isnan(t[t.metric=="AP"].value.iloc[0]))
        self.assertFalse(t[t.metric=="AP"].supported.iloc[0])
        self.assertTrue(t[t.metric=="Brier"].supported.iloc[0])

if __name__=="__main__":
    with run("draft","synthetic-tests"):
        suite=unittest.defaultTestLoader.discover("tests")
        with open("results/unit_tests.txt","w",encoding="utf8") as f:
            result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
        print(Path("results/unit_tests.txt").read_text())
        if not result.wasSuccessful():raise RuntimeError("Tests failed")

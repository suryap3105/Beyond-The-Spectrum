"""Exercise only the in-memory contract with invented fixture rows and a fake reference."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from unittest.mock import patch
import pandas as pd,numpy as np
import final_once as once
from villar import mean

class Once(unittest.TestCase):
    def test_no_files(self):
        n=20
        t=np.arange(n)*1.5
        a=pd.DataFrame(dict(oid="fixture",parent="mock",type="SN II",family="II",source="synthetic",registry_screen=False,
               strict_exact=True,n=n,trigger=57000.,peak_year=2015,mjd=t+57000,band=np.arange(n)%2,pid=np.arange(n),
               flux=mean(t,125.,-.5,8.,12.,5.,25.),sigma=.5,magpsf=18.,ebv=.03))
        def fake(q):
            self.assertEqual(len(q),n)
            return pd.DataFrame(dict(H=[-.5],B=[.9],supported=True),index=["fixture"])
        def compute(items):
            from photometry import extract
            return pd.DataFrame([extract(item) for item in items]).set_index("parent")
        spec=dict(model="stub",artifacts={"sample":""},options=[],calibration=None,cutoff=None,abstain_all=True)
        config=dict(baseline=spec,final={**spec,"calibration":(.8,-1.),"abstain_all":False,"cutoff":.1})
        with patch.object(once,"compute",compute),patch.object(once,"predict",wraps=once.predict) as count:
            scores=once.evaluate_memory(a,config,{"sample":.5},fake)
            self.assertEqual(count.call_count,1)
        self.assertEqual(scores.final.iloc[0],scores.baseline.iloc[0])
        self.assertLess(scores.final_prob.iloc[0],.5)
        self.assertFalse(scores.baseline_call.iloc[0])
        self.assertTrue(scores.final_call.iloc[0])
        self.assertEqual(scores.y.iloc[0],0)
        self.assertFalse(scores.H_call.iloc[0])
        self.assertTrue(scores.B_call.iloc[0])
if __name__=="__main__":
    from common import run
    with run("verification","toy-inference"):
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Once)
        if not unittest.TextTestRunner().run(suite).wasSuccessful():raise ValueError("Synthetic test failed")

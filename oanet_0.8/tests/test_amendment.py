import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from g4_amendment import *

class Amendment(unittest.TestCase):
    def test_first_fold(self):
        s=pd.DataFrame({"parent":list("abcde"),"fold":[2019,2020,2021,2022,2023]})
        p,h=pool_predictions(s)
        self.assertEqual(list(p.parent),list("bcde"))
        self.assertEqual(list(h.parent),["a"])
        with self.assertRaises(ValueError):pool_predictions(s.assign(fold=2024))
        with self.assertRaises(ValueError):pool_predictions(pd.concat([s,s]))
    def test_order(self):
        good=dict(supported=True,low=.1)
        self.assertEqual(ranking_decision([],"fixed_phase",good),"keep")
        self.assertEqual(ranking_decision(ORDER[:1],"dropout",dict(supported=True,low=0)),"reject")
        self.assertEqual(ranking_decision(ORDER[:3],"host",good),"skip_no_time_safe_join")
        for k in ("two_stage","platt","host"):
            with self.assertRaises(ValueError):ranking_decision([],k,good)
    def test_remap(self):
        # Same ordering for both forecasts in each example.
        a=pd.DataFrame(dict(parent=np.arange(100),y=[0,1]*50,raw=[.4,.6]*50,platt=[.05,.95]*50))
        self.assertTrue(calibration_decision(a)[0])
        self.assertFalse(calibration_decision(a.assign(platt=a.raw))[0])
        self.assertFalse(calibration_decision(a.assign(raw=a.platt,platt=a.raw))[0])
        with self.assertRaises(ValueError):calibration_decision(a.assign(AP=0))
    def test_reliability_guard(self):
        # Better Brier but a larger fixed-bin absolute calibration error.
        a=pd.DataFrame(dict(parent=np.arange(200),y=[0]*160+[1]*40,raw=[0.0]*160+[.25]*40,platt=[.16]*160+[.84]*40))
        keep,d=calibration_decision(a)
        self.assertLess(d["Brier"]["high"],0)
        self.assertGreater(d["ECE"]["value"],0)
        self.assertFalse(keep)
    def test_endpoint_bins(self):
        s=calibration_losses(np.array([0,0,1,1]),np.array([0,.1,.9,1]),np.ones((1,4)))
        self.assertAlmostEqual(s["ECE"][0],.05)
        self.assertAlmostEqual(s["Brier"][0],.005)

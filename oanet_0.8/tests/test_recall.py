"""Invented parents only. Never open the survey data."""
from pathlib import Path
import sys, unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import pandas as pd
import numpy as np
from recall_policy import half, mapped, prior_for, before, eligible
from registry_audit import future_from_cache, rate_delta
from heldout_tables import ap_verdict
import final_once

class Recall(unittest.TestCase):
    def test_highest_threshold_even_odd(self):
        self.assertEqual(half([1,1,1,1,0],[.1,.5,.2,.8,.9]),.5)
        self.assertEqual(half([1,1,1,0],[.3,.5,.1,.95]),.3)
        self.assertEqual(half([0,1,1,1,1],[.99,.7,.7,.3,.7]),.7)
        self.assertTrue(np.isinf(half([],[])))
        for y in ([1,1],[0,0]):self.assertTrue(np.isinf(half(y,[.3,.4])))
        with self.assertRaises(ValueError):half([1,0],[.3,np.nan])
    def test_threshold_includes_ties(self):
        s=np.array([.7,.7,.7,.1,.3,.99])
        y=np.array([1,1,0,1,1,0])
        c=half(y,s)
        self.assertEqual(list(s>=c),[True,True,True,False,False,True])
        self.assertTrue(np.isinf(mapped(np.inf,[1,-2])))
        self.assertTrue(np.array_equal(s>=c,np.array([mapped(x,[.9,-1]) for x in s])>=mapped(c,[.9,-1])))
    def test_past_time_guard(self):
        b=before(2023)
        t=pd.DataFrame(dict(fold=[2019,2020,2021,2022,2022,2023],last=[1,1,1,b-1,b,b-1]))
        self.assertEqual(prior_for(t,2023).index.tolist(),[3])
        self.assertTrue(prior_for(t,2020).empty)
        self.assertEqual(prior_for(t.drop(3),2023).index.tolist(),[2])
    def test_both_conditions_required(self):
        z=pd.DataFrame(dict(scope="primary",contrast=["recall_minus_final_old","precision_minus_prevalence"],low=[.2,.1],supported=True))
        self.assertTrue(eligible(z))
        self.assertFalse(eligible(z.assign(low=[.2,0])))
        self.assertFalse(eligible(z.assign(supported=[False,True])))
    def test_inconclusive_means_inconclusive(self):
        for lo,hi in [(-.1,.2),(0,.2),(-.1,0),(0,0)]:
            self.assertEqual(ap_verdict(0,lo,hi,2000),"inconclusive")
        self.assertEqual(ap_verdict(.1,.01,.2,1000),"higher AP")
        self.assertEqual(ap_verdict(-.1,-.2,-.01,1000),"lower AP")
        self.assertIn("unsupported",ap_verdict(.1,.01,.2,999))
        self.assertIn("unsupported",ap_verdict(np.nan,.01,.2,2000))
    def test_exposure_distinct_from_label(self):
        d=pd.DataFrame(dict(parent=list("abcd"),type=["SN Ib","SN Ic","SN Ib/c","SN Ia"],
            family=["Ibc"]*3+["Ia"],source="fake",registry_screen=[True,True,False,False],
            strict_exact=[False,False,True,True],y=[1,1,1,0],final_call=[1,0,0,1],baseline_call=[0,1,1,1]))
        rc,rd,rm=future_from_cache(d)
        r=rc[rc.registry&rc.arm.eq("final")].iloc[0]
        self.assertEqual((r.TP,r.FN,r.controls,r.FPR),(1,1,0,"undefined"))
        self.assertTrue(pd.isna(r.FP))
        self.assertEqual(rd[rd.arm.eq("final")].value.iloc[0],.5)
        self.assertEqual(rm.N.sum(),len(d))
        self.assertEqual(rate_delta(0,0,1,2)["interpretation"],"undefined")
        with self.assertRaises(ValueError):future_from_cache(d.assign(strict_exact=True))
        with self.assertRaises(ValueError):future_from_cache(d.assign(y=1))
    def test_no_authorization_stops_before_inputs(self):
        # The fixture explicitly mocks a denied approval. It cannot reach the file system.
        with patch.object(final_once,"approved"),patch.object(final_once,"configured") as cfg,patch.object(Path,"is_file",return_value=False),patch.object(Path,"read_bytes",side_effect=AssertionError("read forbidden")):
            with self.assertRaises(PermissionError):final_once.execute()
            cfg.assert_not_called()

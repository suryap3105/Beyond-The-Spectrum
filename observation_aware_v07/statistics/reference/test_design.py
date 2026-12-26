"""Only generated data and the sealed historical planning aggregates are used."""
from planning import fixture, plans, mix
from design import *
from scipy.stats import binom
import unittest


class Design(unittest.TestCase):
    def setUp(self):
        self.c,self.q=fixture()

    def test_frozen_policy(self):
        self.assertFalse(P["approval"] or P["registration"] or P["selected_alternative"])
        self.assertEqual(P["positive_minima"]["Ibc_unspecified"],15)
        self.assertEqual(sum(P["positive_minima"].values()),100)
        self.assertAlmostEqual(P["calibration_error"]+P["qualification_error"],P["family_error"])

    def test_rank_and_ties(self):
        self.c.loc[1:,"H"]=np.arange(1500,dtype=float)
        self.c.loc[0,"H"]=2000.
        result=calibrate(self.c)
        self.assertEqual(result["rank"],15)
        self.assertEqual(result["H"]["cut"],1485.)
        self.assertEqual(result["H"]["strict_above_known"],14)
        self.assertEqual(result["B"]["ties"],1500)
        self.assertEqual(result["B"]["strict_above_all"],0)
        self.c.loc[1484:1489,"H"]=1485.
        self.assertEqual(calibrate(self.c)["H"]["strict_above_known"],11)

    def test_clustered_calibration(self):
        for block,rank in [(1,15),(2,12),(3,8),(5,3),(10,0),(20,0)]:
            f=plan(1500,0,block)
            self.assertEqual(f["rank"],rank)
            self.assertEqual(f["upper"]<=LIMIT,bool(rank))
        self.c.host=["a"+str(i//20) for i in self.c.index]
        self.assertEqual(evaluate(self.c,self.q)["status"],"INCOMPLETE")
        self.assertEqual(plan(1499,0,1)["rank"],0)

    def test_analytic_calibration(self):
        # For equal perfectly dependent blocks the count has an exact binomial tail.
        for b in [1,2,3,5,10,20]:
            for n in [1500,6000,12000]:
                z=plan(n,0,b)
                if z["rank"]:
                    exact=binom.cdf((z["rank"]-1)//b,n//b,LIMIT)
                    self.assertLessEqual(exact,P["calibration_error"]/2)

    def test_unresolved_calibration(self):
        self.c.loc[1:2,"host_verified"]=False
        a=calibrate(self.c)
        self.assertEqual((a["known"],a["unknown"],a["b"]),(1498,2,3))
        self.assertTrue(0<a["rank"]<15)
        self.c.loc[1:2,"B"]=1e5
        b=calibrate(self.c)
        self.assertEqual(a["B"]["cut"],b["B"]["cut"])
        self.assertEqual(b["B"]["strict_above_all"],2)
        self.c.host_verified=False
        self.assertEqual(calibrate(self.c)["rank"],0)

    def test_zero_boundary(self):
        self.assertAlmostEqual(bound(0,2200,20,.05,True),1-.05**(1/110))
        self.q.host=["cluster"+str(i//20) for i in self.q.index]
        r=evaluate(self.c,self.q)
        self.assertGreater(r["FPR"][1],LIMIT)
        self.assertFalse(r["checks"]["upper_fpr"])
        self.assertFalse(r["checks"]["precision"])
        self.assertEqual(r["status"],"FAIL")

    def test_unresolved_qualification(self):
        base=evaluate(self.c,self.q)
        self.q.loc[self.q.index[-20:],"host_verified"]=False
        self.q.loc[:9,"host_verified"]=False
        a=evaluate(self.c,self.q)
        self.assertEqual((a["positives"],a["negatives"],a["negative_block"]),(200,2200,21))
        self.assertGreater(a["FPR"][1],base["FPR"][1])
        self.assertLess(a["sensitivity"][0],base["sensitivity"][0])
        self.assertLess(a["standardized_precision"][0],base["standardized_precision"][0])
        self.assertLess(a["ordinary"]["lower"],base["ordinary"]["lower"])
        self.assertLess(a["overall"]["lower"],base["overall"]["lower"])

    def test_unknowns_are_not_singletons(self):
        self.q.host_verified=False
        r=evaluate(self.c,self.q)
        self.assertEqual(r["sensitivity"],[0.,1.])
        self.assertEqual(r["FPR"],[0.,1.])
        self.assertEqual(r["ordinary"]["lower"],-1.)
        self.assertEqual(r["status"],"FAIL")

    def test_isolation(self):
        for name,value in [("parent","cal0"),("host","cal1"),("regime","new cadence"),
                           ("host","unknown"),("subtype","Ib/c"),("B",np.inf),("parent","eval1")]:
            d=self.q.copy()
            d.loc[0,name]=value
            with self.assertRaises(ValueError):evaluate(self.c,d)
        self.q.regime="different field selection"
        with self.assertRaises(ValueError):evaluate(self.c,self.q)

    def test_paired_and_no_promotion(self):
        base=evaluate(self.c,self.q)
        self.assertEqual(base["status"],"DESIGN_CRITERIA_MET")
        self.assertFalse(base["promotion"] or base["approval"] or base["registration"])
        self.q.loc[0,"B"]=0.
        r=evaluate(self.c,self.q)
        self.assertFalse(r["checks"]["no_loss"])
        self.assertEqual(r["status"],"FAIL")

    def test_subtype_floors_unchanged(self):
        self.q.loc[self.q.subtype=="Ibc_unspecified","subtype"]="Ib"
        a=evaluate(self.c,self.q)
        self.assertEqual(a["status"],"INCOMPLETE")
        self.assertEqual(a["subtypes"]["Ibc_unspecified"]["parents"],0)

    def test_historical_mix(self):
        data=plans()
        a=data.query("positive_n==180 and period=='2019_25_legacy_proxy' and not historical_uncertainty")
        self.assertAlmostEqual(a.floor_probability.iloc[0],.0004072341,places=8)
        self.assertAlmostEqual(a.floor_probability.iloc[1],.99646,places=5)
        self.assertTrue((data.floor_probability.to_numpy().reshape(-1,2)[:,1]>=
                         data.floor_probability.to_numpy().reshape(-1,2)[:,0]-1e-10).all())
        by=dict(mix())
        np.testing.assert_array_equal(by["2019_24"]+by["2025"],by["2019_25_legacy_proxy"])

if __name__=="__main__":unittest.main(verbosity=2)

"""Independent numerical, provenance, split, calibration and denominator checks."""
import json,sys
from pilot import *
from network import pack,posterior,validate
from scipy.special import expit
from scipy.stats import beta
import unittest

OUT=ROOT/"results"


class PilotAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.obs,cls.draws,cls.s=load_data(ROOT/"features")
        cls.pred=pd.read_csv(OUT/"predictions.csv")
        cls.splits=pd.read_csv(OUT/"splits.csv",dtype={"host":str})
        cls.metrics=pd.read_csv(OUT/"metrics.csv")

    def test_provenance(self):
        for name in ["inputs.json","sdss_inputs.json"]:
            for k,item in json.loads((ROOT/"intake"/name).read_text()).items():
                self.assertEqual(digest(ROOT/"public"/k),item["sha256"])
        for p in [ROOT/"pilot.py",ROOT/"features/arrays.npz",ROOT/"features/roster.csv",ROOT/"features/design.json"]:
            self.assertEqual(digest(p),json.loads((OUT/"lock.json").read_text())[p.name])

    def test_eligibility(self):
        screen=pd.concat([pd.read_csv(ROOT/"intake"/k) for k in ["screen.csv","sdss_screen.csv"]])
        clean=screen[screen.status=="development_only"]
        self.assertEqual(len(screen),753)
        self.assertEqual(set(clean.oid),set(self.d.donor))
        self.assertTrue((~clean.prior_name & (clean.prior_arcsec>3) & (clean.peer_arcsec>3)).all())
        self.assertFalse(clean.family.eq("Ibc").any())
        self.assertFalse(set(self.d.donor) & set(screen.loc[screen.status!="development_only","oid"]))
        self.assertEqual(len(self.d.donor.unique()),107)

    def test_gradients_and_padding(self):
        net=Temporal()
        inputs=pack([self.obs[0],self.obs[1]])
        pool,raw=net.forward(inputs)
        np.testing.assert_allclose(net.transform([self.obs[1]])[0],pool[1],atol=1.e-12)
        net.forward(inputs)
        direction=np.array([.25,-.6])
        gradients=net.gradients(direction)
        for p,g in zip(net.params,gradients):
            for k in [0,p.size//2]:
                old=p.flat[k]
                p.flat[k]=old+1.e-5
                plus=direction@net.forward(inputs)[1]
                p.flat[k]=old-1.e-5
                minus=direction@net.forward(inputs)[1]
                p.flat[k]=old
                self.assertAlmostEqual((plus-minus)/2.e-5,g.flat[k],places=6)

    def test_sparse_and_bad_error(self):
        v=self.obs[1][:1].copy()
        draws,_=posterior(v,19)
        self.assertTrue(np.isfinite(draws).all() and (draws.std(axis=0)>0).all())
        v[0,3]=0
        with self.assertRaises(ValueError):validate(v)

    def test_partitions(self):
        for label,p in self.splits.groupby("fold"):
            for key in ["host","donor","oid"]:
                self.assertEqual(p.groupby(key).role.nunique().max(),1)
            self.assertEqual(set(p.role),{"train","probability","threshold","test"})
            self.assertTrue(p.loc[p.role!="test","oid"].str.startswith("sim").all())
            q=p.merge(self.d[self.d.view.eq("matched")][["oid","survey","era"]],on="oid",validate="one_to_one")
            if label=="omit_CSP":
                self.assertTrue((q.survey.eq("CSP-I")==q.role.eq("test")).all())
            else:
                self.assertTrue(q.survey.eq("SDSS-II").all())
                self.assertTrue((q.era.eq(int(label[-4:]))==q.role.eq("test")).all())
            rows=self.pred[self.pred.fold==label]
            self.assertTrue(rows.groupby("oid").method.nunique().eq(5).all())
            self.assertEqual(set(rows.oid),set(q[q.role=="test"].oid))

    def test_preserve_raw_calls(self):
        d=self.pred
        self.assertFalse(d.duplicated(["fold","method","oid"]).any())
        self.assertTrue(d.prob.between(0,1).all())
        self.assertTrue((d.call==(d.prob>d.cut)).all())
        spec=d[d.method=="specialists"]
        np.testing.assert_allclose(spec.uncalibrated,spec.p_cc*spec.p_ibc_given_cc,atol=1e-12)
        self.assertTrue(spec.shape_sd.ge(0).all())
        for rec in self.metrics.itertuples():
            q=d[(d.method==rec.method)&(d.source==rec.source)&(d.fold==rec.fold)]
            self.assertEqual(len(q),rec.positive+rec.negative)
            self.assertEqual(rec.FP,int((q.call & (1-q.truth)).sum()))
            self.assertEqual(rec.TP,int((q.call & q.truth).sum()))
            self.assertEqual(rec.raw_FP_abstained,int((q.call & (1-q.truth) & q.abstain).sum()))

    def test_paired_views_and_queue(self):
        stress=pd.read_csv(OUT/"stress.csv")
        self.assertTrue(stress.groupby(["oid","fold","method"]).view.nunique().eq(len(VIEWS)).all())
        ranking=pd.read_csv(OUT/"queue.csv")
        self.assertTrue(ranking.simulation_only.all() and ranking.oid.str.startswith("sim").all())
        self.assertFalse(ranking.duplicated(["fold","oid"]).any())
        self.assertTrue(ranking.groupby("fold").oid.size().eq(8).all())


def diagnostic():
    d=pd.read_csv(OUT/"predictions.csv")
    z=d[d.method=="specialists"].copy()
    z["bin"]=np.minimum((z.prob*5).astype(int),4)
    z["err"]=(z.truth-z.prob)**2
    z["missed"]=(1-z.call)*z.truth
    z["false_alert"]=z.call*(1-z.truth)
    z["absolute_error"]=abs(z.truth-z.prob)
    z["spread_band"]=pd.cut(z.shape_sd,[-1,.05,.15,2],labels=["low","middle","high"])
    path=ROOT/"diagnostics"
    path.mkdir()
    for group in ["bin","subtype","spread_band","abstain"]:
        z.groupby(["fold","source",group],observed=True).agg(
            n=("oid","size"),true_fraction=("truth","mean"),predicted=("prob","mean"),
            mean_shape_sd=("shape_sd","mean"),brier=("err","mean"),mae=("absolute_error","mean"),
            missed=("missed","sum"),false_alerts=("false_alert","sum")).to_csv(path/(group+".csv"))
    z.loc[z.missed.eq(1)|z.false_alert.eq(1)].to_csv(path/"errors.csv",index=False)


if __name__=="__main__":
    if sys.argv[1:]==["report"]:
        diagnostic()
    else:
        unittest.main()

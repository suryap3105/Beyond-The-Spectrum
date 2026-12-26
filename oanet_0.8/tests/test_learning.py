"""All inputs are synthetic. No access to a study record."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from learning import *
from augment import examples

class Learning(unittest.TestCase):
    def setUp(self):
        years=np.repeat(np.arange(2018,2024),10)
        self.t=pd.DataFrame(dict(peak_year=years,last=[before(y)+100 for y in years],y=[0,1]*30),
                            index=["p"+str(i) for i in range(60)])
        self.t["family"]=np.where(self.t.y,"Ibc","Ia")
    def test_last_year(self):
        t=self.t
        pred=t.assign(raw=t.y*.7+.1,fold=t.peak_year)
        for year in [2019,*POOL,2024]:
            fit,val=sets(t,year)
            prev=previous(fit,pred)
            self.assertFalse(set(prev.index)&set(val.index))
            if year<=2020:self.assertTrue(prev.empty)
            else:self.assertEqual(set(prev.fold),{year-1})
            self.assertTrue((fit["last"]<before(year)).all())
    def test_no_calls(self):
        t=self.t.assign(raw=.25)
        cal,thr=policy(t.iloc[:0],True)
        self.assertEqual(thr,np.inf)
        self.assertIsNone(cal)
        self.assertIsNone(calibration(t.assign(raw=1-t.y)))
        self.assertIsNone(calibration(t[t.y.eq(0)]))
    def test_clip(self):
        p=transform(np.array([0,.0001,.5,.9999,1.]),(.5,.1))
        self.assertEqual(p[0],p[1])
        self.assertEqual(p[-1],p[-2])
        self.assertTrue(np.all(np.diff(p)>=0))
    def test_inner(self):
        t=self.t
        pred=pd.DataFrame({str(k):1-t.y for k in GRID},index=t.index)
        pred[str(GRID[-1])]=t.y
        for year in (2019,2020):
            self.assertEqual(tune(sets(t,year)[0],pred,GRID),(GRID[0],0))
        self.assertEqual(tune(sets(t,2022)[0],pred,GRID),(GRID[-1],20))
    def test_copy_rules(self):
        fit,val=sets(self.t,2021)
        v={p:np.column_stack([np.arange(10)+r["last"]-10,np.tile([0,1],5),np.ones(10),np.ones(10)*.1])
            for p,r in self.t.iterrows()}
        a=list(examples(v,fit,2021));b=list(examples(v,fit,2021))
        self.assertEqual(len(a),3*len(fit))
        for (i,x),(j,y) in zip(a,b):
            self.assertEqual(i,j)
            self.assertNotIn(i.split("#")[0],val.index)
            self.assertIn(i.split("#")[0],fit.index)
            np.testing.assert_array_equal(x,y)
            if i.endswith("#1"):self.assertEqual(len(set(x[:,1])),1)
    def test_science_fields(self):
        prohibited={"parent","type","trigger","source","y","peak_year","family","ra_deg","dec_deg","ebv"}
        for stable in [True,False]:self.assertFalse(set(fields(stable)) & prohibited)
        self.assertEqual(train_model(pd.DataFrame({"family":["II"],"y":[0],"x":[1]}),["x"],GRID[0],"Ibc"),0.)

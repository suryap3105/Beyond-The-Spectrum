"""Small regression and full-cohort consistency tests. No writes or downloads."""
import unittest
import joblib
import numpy as np
import pandas as pd
from sample import C,D,usable,schedule,roster,roles
from light import shape
from extend import constraints
from quantum import states,project,EDGES
from policies import read

OUT = D/'results'


class TestM(unittest.TestCase):
    def test_failed_and_delayed_visit_accounting(self):
        a = np.array([[0,0,10,1,0],[1,1,np.nan,18,0],[2,0,99,1,1],[3,1,12,1,0],
                      [4,0,12,1,0],[5,1,12,1,0],[7,0,10,1,0],[12,1,15,1,0],
                      [16,0,12,1,0],[22,1,12,1,0],[91,1,15,1,0]])
        for arm in ['pair4','decline']:
            chosen = schedule(a,arm)
            self.assertTrue(1 in chosen and 2 in chosen)
            self.assertLessEqual(len(chosen),7)
            self.assertNotIn(10,chosen)
            # Neither a future flux nor its availability may affect the choice to spend that slot.
            for i in range(1,len(a)):
                b = a[:i+1].copy()
                b[i,2:] = [np.nan,19,1]
                self.assertTrue(np.array_equal(chosen[chosen<=i],schedule(b,arm)))

    def test_observability(self):
        a = np.array([[10,0,100,2],[10.2,1,105,2],[14,0,90,2],[14.1,1,94,2]])
        self.assertFalse(usable(a[:2]))
        self.assertTrue(usable(a))
        self.assertEqual(shape(a)['rate'],1)
        self.assertEqual(shape(a[:2])['rate'],0)
        self.assertEqual(shape(a[::2])['precise'],0)
        values = constraints(a,np.empty((0,3)))
        self.assertEqual(values['penalty'],0)
        self.assertEqual(values['free_age'],values['bound_age'])
        self.assertGreaterEqual(constraints(a,np.array([[-1.,0,10.]]))['penalty'],0)

    def test_projected_states(self):
        x = np.random.default_rng(91).normal(size=(40,8))
        a = states(x,EDGES['product'])
        theta = x[:,:4]+x[:,4:]
        np.testing.assert_allclose(project(a),np.c_[np.cos(theta),np.sin(theta)],atol=1.e-12)
        for edges in EDGES.values():
            psi = states(x,edges)
            np.testing.assert_array_equal(project(psi,256,5),project(psi,256,5))

    def test_roles_and_coverage(self):
        h,y,sp,_ = roster()
        test = np.concatenate([roles(k,h)[-1] for k in range(5)])
        np.testing.assert_array_equal(np.sort(test),np.arange(len(h)))
        self.assertEqual(np.bincount(y[sp]).tolist(),[1165,245,83])
        v = pd.read_csv(OUT/'visits.csv')
        streams = joblib.load(C/'streams.joblib')
        for row in v[v.arm.isin(['pair4','decline'])].itertuples():
            a = streams[row.oid][0]
            idx = np.fromstring(row.selected,sep=' ',dtype=int)
            self.assertEqual(len(idx),row.attempts)
            self.assertLessEqual(len(idx),7)
            self.assertEqual(row.failed+row.measured,row.attempts)
            np.testing.assert_array_equal(schedule(a,row.arm),idx)

    def test_automatic_and_review_separation(self):
        h,Y,sp,_,ids,m = read(OUT)
        ref = m['H'][:,3]==2
        a = np.load(OUT/'decisions.npz')
        r = np.load(OUT/'queues.npz')
        for key in a.files[1:]:
            if key.split('__')[-1] in ['add','both','sed','reverse','confirm']:
                self.assertTrue(a[key][ref].all())
        for key in r.files[1:]:
            self.assertFalse(r[key][ref].any())
            self.assertEqual(np.count_nonzero(r[key]),int(key.split('__')[-1]))
        t = pd.read_csv(D/'timing/chronology.csv',index_col='oid').loc[ids]
        self.assertEqual(len(t),1493)
        self.assertEqual(sum(t.target),52)
        self.assertTrue(np.array_equal(t.H,ref))
        self.assertTrue(np.array_equal(t.ibc,Y[sp]==2))
        np.testing.assert_array_equal(ref|(t.margin_90>0),a['bound_all90__add'])


if __name__=='__main__':
    unittest.main()

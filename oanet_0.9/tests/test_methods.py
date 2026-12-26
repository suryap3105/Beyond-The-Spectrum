import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from cohorts import clip,family,sphere,screen
from evaluate import ap_batch,yield_batch,select,counts,wilson,score
from features import shape,transform
from fits import thin,fit_parent
from models import encode

class Methods(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0,0,20,1],[3,1,5,1],[5,0,13,2],[8,1,21,1],[90,0,12,1]],float)

    def test_endpoint(self):
        self.assertEqual([family('SN '+s) for s in ['Ib','Ic','Ib/c','Ic-BL','Ibn','Icn','IIb','Ib-pec','Ib-Ca-rich']],
                         ['Ibc']*4+['exclude','exclude','II','exclude','exclude'])

    def test_future_and_scale(self):
        a=np.vstack((self.x,[90.001,1,999,1],[2,0,3,1],[1,0,2,0]))
        np.testing.assert_array_equal(clip(a),self.x)
        self.assertIsNone(clip(self.x,150))
        b=self.x.copy()
        b[:,0]+=58211
        b[:,2:]*=.5
        for c,v in shape(self.x).items():
            if not c.startswith('level_'):
                np.testing.assert_allclose(v,shape(b)[c],equal_nan=True)

    def test_wrap(self):
        self.assertEqual(screen(sphere([359.9999,.0001,2],[1,1,1])).tolist(),[True,True,False])

    def test_missing(self):
        f=shape(self.x[:1])
        self.assertEqual(f['obs_1_n'],0)
        self.assertTrue(np.isnan(f['shape_colour3']))
        self.assertEqual(fit_parent('x',self.x)['blue_status'],'few_epochs')

    def test_train_medians(self):
        x,t=encode(pd.DataFrame({'a':[1,3,np.nan],'b':[np.nan]*3}),
                   pd.DataFrame({'a':[np.nan,500],'b':[101,1]}))
        np.testing.assert_array_equal(t[0],[2,1])
        self.assertEqual(x.shape,(3,2))

    def test_copies(self):
        self.assertEqual(len(transform('a',self.x,True)),5)
        self.assertEqual(len(transform('a',self.x,False)),3)
        np.testing.assert_array_equal(thin(self.x,'x')[0],self.x[0])

    def test_tie_blocks(self):
        self.assertEqual(select([.9,.8,.8,.2],2).tolist(),[True,False,False,False])
        self.assertEqual(select([.8,.8,.1],2).sum(),2)
        self.assertEqual(select([.8]*11).sum(),0)
        g=pd.DataFrame(dict(n=[1]*11,year=[2022]*11,y=[1]*3+[0]*8,sd=[.01]*11,a=[.7]*11))
        self.assertEqual(score(g,'a',True)['missed'],3)

    def test_bootstrap(self):
        y=np.array([0,1,1,0,0,1]*6)
        s=np.array([.1,.7,.9,.1,.3,.3]*6)
        years=np.repeat([2021,2022],18)
        W=counts(np.random.default_rng(9),years,60)
        for w,ap,h in zip(W,ap_batch(y,s,W),yield_batch(y,s,years,W)):
            self.assertEqual(w[:18].sum(),18)
            self.assertAlmostEqual(ap,average_precision_score(np.repeat(y,w),np.repeat(s,w)))
            val=0
            for yr in [2021,2022]:
                i=np.repeat(np.arange(len(y)),w*(years==yr))
                val+=sum(y[i][select(s[i])])
            self.assertEqual(val,h)

    def test_wilson(self):
        lo,hi=wilson(0,10)
        self.assertAlmostEqual(lo,0)
        self.assertAlmostEqual(hi,.2775328,places=6)
        self.assertTrue(np.isnan(wilson(0,0)[0]))

if __name__=='__main__':
    unittest.main()

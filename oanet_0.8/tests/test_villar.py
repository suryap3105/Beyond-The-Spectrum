import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from villar import *

class Villar(unittest.TestCase):
    def test_transition(self):
        args=(100,-.2,10,12,5,25)
        self.assertAlmostEqual(mean(10,*args),50)
        self.assertAlmostEqual(mean(22,*args),97.6/(1+np.exp(-12/5)))
        self.assertAlmostEqual(mean(47,*args),97.6*np.exp(-1)/(1+np.exp(-37/5)))
        self.assertAlmostEqual(mean(22-1e-9,*args),mean(22+1e-9,*args))
    def test_fit_invariance(self):
        t=np.arange(0,75,1.75)
        y=mean(t,100,-.15,12,10,5,25)
        a=fit(t+60000,y,np.ones_like(t))
        b=fit(t[::-1]+60000,2*y[::-1],2*np.ones_like(t))
        self.assertEqual((a.status,b.status),("ok","ok"))
        self.assertLess(a.residual,1e-6)
        f=combine(b,a)
        for k in (0,10,30):
            self.assertAlmostEqual(f["g_minus_r_"+str(k)],-2.5*np.log10(2))
        self.assertTrue(np.isnan(a.value(59999.99)))
        self.assertTrue(np.isnan(a.value(60080)))
        self.assertNotIn("g_success",combine(b,a,True))
    def test_missing_band(self):
        a=fit([],[],[])
        b=fit([1]*10,[1]*10,[1]*10)
        self.assertEqual(b.status,"few_epochs")
        self.assertTrue(np.isnan(combine(a,b)["g_minus_r_0"]))
        self.assertEqual(combine(a,b)["g_success"],0)
        self.assertTrue(np.isnan(combine(a,b,True)["g_fractional_rate_10"]))
        with self.assertRaises(ValueError):fit([1],[1],[0])
        with self.assertRaises(ValueError):fit([1],[],[1])

import unittest
import numpy as np

from features import declines
from audit import top


class CoverageTest(unittest.TestCase):
    def test_wrong_band_or_low_snr_cannot_bridge_gap(self):
        for band in [0,1]:
            for d in [10,15,25]:
                for bridge in [(d-1,1-band,8,1),(d-1,band,2,1)]:
                    obs = [[0,band,15,1],bridge,[d+1,band,7,1]]
                    old,new,gap = declines(obs)
                    key = "gr"[band]+"_dm"+str(d)
                    self.assertIn(key,old)
                    self.assertNotIn(key,new)
                    self.assertEqual(gap[key],d+1)

    def test_exact_limits(self):
        obs = [[0,1,20,1],[11,1,9,1],[19,1,3,1]]
        old,new,gap = declines(obs)
        self.assertEqual(gap["r_dm15"],8)
        self.assertAlmostEqual(new["r_dm15"],old["r_dm15"])
        for x in [[[0,1,20,1],[10.99,1,9,1],[19,1,3,1]],
                  [[0,1,20,1],[12,1,9,1],[19.01,1,3,1]]]:
            self.assertNotIn("r_dm15",declines(x)[1])

    def test_peak_and_incomplete_coverage(self):
        self.assertFalse(declines([[0,0,5,1],[12,0,9,1],[15,0,7,1]])[1])
        self.assertFalse(declines([[0,0,5,1]])[1])

    def test_negative_ties_excluded(self):
        np.testing.assert_array_equal(top([5.,4.,3.,2.],[4.,3.,3.],2),[True,True,False,False])
        np.testing.assert_array_equal(top([5.,4.],[4.,3.],0),[True,False])


if __name__ == "__main__":
    unittest.main()

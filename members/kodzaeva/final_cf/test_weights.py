import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
import experiment as e

class WeightsTest(unittest.TestCase):
    def test_count_times_last_age_and_cold(self):
        # Two purchases of asset 0, last 90 days ago; one of asset 1, 1 day ago.
        D = SimpleNamespace(uidx={'warm':0, 'cold':1})
        ctx = {'A':3, 'c':200, 'pb':pd.DataFrame({'u':[0,0,0], 'a':[0,0,1], 'day':[1,110,199]})}
        W = e.numeric_weights(D, ctx, ['warm','cold'])
        expected = np.array([2*np.exp(-1), np.exp(-1/90), 0])
        np.testing.assert_allclose(W[0], expected/expected.sum())
        np.testing.assert_array_equal(W[1], 0)

    def test_zero_signal_popularity_and_repeat_isolation(self):
        from unittest.mock import patch
        D = SimpleNamespace(uidx={'u':0}, assets=['a','b','c','d','e','f','g','h','i','j','k'], aidx={a:i for i,a in enumerate('abcdefghijk')})
        pb = pd.DataFrame({'u':[0,0], 'a':[0,1], 'day':[199,110], 'buy':[True,True], 'sell':[False,False]})
        ctx={'A':11,'c':200,'pb':pb,'past':pb,'elig':np.ones(11,bool),'UI':np.array([[1,1,0,0,0,0,0,0,0,0,0]],dtype=float),'S':np.zeros((11,11)), 'meta':pd.DataFrame(index=list('abcdefghijk'))}
        with patch.object(e,'_build_cobuy',return_value=ctx):
            p,W,_=e.predict(D,'unused',['u'])
            q,_,_=e.predict(D,'unused',['u'],{'u':{'a':0,'b':1}})
        self.assertEqual(p['u']['B_cf'],p['u']['popularity'])
        self.assertEqual(p['u']['C_cf_repeat'],q['u']['D_cf_repeat'])
        self.assertEqual(p['u']['C_cf_repeat'][0],'a')

if __name__ == '__main__': unittest.main()

import unittest
from evaluate_500 import summarize
from reuse_cache import validate_inputs

class ExtendedTests(unittest.TestCase):
    def test_groups_and_empty_truth(self):
        records=[]
        for uid,c,d in [('a',.2,.4),('b',0,0)]:
            for method,v in [('C_cf_repeat',c),('D_cf_repeat',d)]:records.append(dict(user_id=uid,method=method,ndcg_at_10=v,relevant_count=int(uid=='a')))
        s=summarize(records,['a','b'],{'a':'valid','b':'short_history'})
        self.assertAlmostEqual(s['paired']['mean_delta'],.1)
        self.assertEqual((s['paired']['wins'],s['paired']['ties'],s['paired']['losses']),(1,1,0))
        self.assertEqual(s['methods']['D_cf_repeat']['users'],2)
        self.assertEqual(summarize(records,[],{})['paired'],None)
    def test_changed_inputs_rejected(self):
        a=dict(rules={},data_sha256={'x':'a'},source_sha256={},config=dict(cutoff='2021-06-01',horizon_days=30,data_dir='x'))
        validate_inputs(a,a)
        with self.assertRaises(ValueError):validate_inputs(a,dict(a,data_sha256={'x':'changed'}))

if __name__=='__main__':unittest.main()

import copy,json,unittest
import user_encoder as u

class EncoderTest(unittest.TestCase):
    def row(self,n=4):
        return dict(user_id='PRIVATE_USER',labels={f'H{i:02d}':f'PRIVATE_ASSET_{i}' for i in range(1,n+1)},
            history=[dict(key=f'H{i:02d}',buy_count=i,days_since_last_buy=10*i) for i in range(1,n+1)],
            numeric_weights={f'PRIVATE_ASSET_{i}':1/n for i in range(1,n+1)})
    def test_prompt_only_allowed_information(self):
        p=u.prompt_for(self.row())
        self.assertNotIn('PRIVATE',p);self.assertIn('days_since_last_buy=10',p)
        self.assertNotIn('attributes',p)
    def test_valid_normalized(self):
        r=self.row();weights,status,_=u.resolve(r,json.dumps({k:2 for k in r['labels']}))
        self.assertEqual(status,'valid');self.assertAlmostEqual(sum(weights.values()),1)
    def test_invalid_fallback(self):
        r=self.row()
        for raw in ['no JSON','{}','{"H01":1,"H01":2}',json.dumps({k:-1 for k in r['labels']}),json.dumps({k:True for k in r['labels']}),json.dumps({k:0 for k in r['labels']}),json.dumps({k:float('nan') for k in r['labels']})]:
            with self.subTest(raw=raw):
                weights,status,_=u.resolve(r,raw)
                self.assertEqual(weights,r['numeric_weights']);self.assertEqual(status,'invalid_fallback')
    def test_short_history_no_response_needed(self):
        r=self.row(3);self.assertEqual(u.resolve(r)[0],r['numeric_weights']);self.assertEqual(u.resolve(r)[1],'short_history')
    def test_cache_mismatch_rejected(self):
        d={'prompt':'original'};r={'descriptor':d,'raw_output':'{}','raw_output_sha256':u.h.sha256_text('{}')}
        self.assertEqual(u.compatible_record(r,d),r)
        with self.assertRaises(ValueError):u.compatible_record(r,{'prompt':'changed'})
        bad=copy.deepcopy(r);bad['raw_output']='tampered'
        with self.assertRaises(ValueError):u.compatible_record(bad,d)

if __name__=='__main__':unittest.main()

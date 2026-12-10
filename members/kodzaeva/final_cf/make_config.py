"""Reconstruct exact historical cohorts from locally supplied licensed FAR-Trans data."""
import argparse,hashlib,json
from pathlib import Path
import experiment as e
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--users',type=int,choices=[100,500],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
meta=json.loads((Path(__file__).parent/'results/protocol.json').read_text());data=a.data_dir.resolve()
for n,h in meta['data_sha256'].items():
    if hashlib.sha256((data/n).read_bytes()).hexdigest()!=h:raise ValueError('Dataset hash mismatch: '+n)
D=e.Data(data);ctx=e._build_cobuy(D,meta['cutoff']);profiles=e.baseline.latest_before(data/'customer_information.csv','customerID',meta['cutoff'])
warm={D.users[i] for i in range(len(D.users)) if ctx['UI'][i].any()}
users=sorted(set(profiles)&warm,key=lambda u:(hashlib.sha256(('42:'+u).encode()).hexdigest(),u))[:a.users]
if hashlib.sha256(json.dumps(users,separators=(',',':')).encode()).hexdigest()!=meta['users_sha256'][str(a.users)]:raise ValueError('Frozen cohort mismatch')
cfg=dict(purpose='teaching_smoke_test' if a.users==100 else 'development',label=f'Previously frozen cohort {a.users}; not new team protocol',cutoff=meta['cutoff'],end_exclusive=meta['end_exclusive'],horizon_days=30,users=users,data_dir=str(data))
with a.output.open('x') as f:json.dump(cfg,f,indent=2);f.write('\n')

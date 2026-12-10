"""CF-side preparation/evaluation of D; inference runs in a separate environment."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import experiment as e
from user_encoder import RULES

def prepare(config,out):
    cfg=json.loads(config.read_text());D=e.Data(cfg['data_dir']);ctx=e._build_cobuy(D,cfg['cutoff']);users=cfg['users'];W=e.numeric_weights(D,ctx,users)
    rows=[]
    for j,uid in enumerate(users):
        b=ctx['pb'][ctx['pb'].u==D.uidx[uid]];history=[];labels={}
        for n,(a,g) in enumerate(b.groupby('a',sort=True),1):
            key=f'H{n:02d}';labels[key]=D.assets[int(a)]
            history.append(dict(key=key,buy_count=len(g),days_since_last_buy=int(ctx['c']-g.day.max())))
        rows.append(dict(user_id=uid,labels=labels,history=history,numeric_weights={D.assets[a]:float(W[j,a]) for a in np.flatnonzero(W[j])}))
    obj=dict(config=cfg,config_sha256=e.hashlib.sha256(config.read_bytes()).hexdigest(),rules=RULES,rows=rows,
        source_sha256={str(p.relative_to(e.REPO)):e.hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(e.__file__),Path(__file__),e.REPO/'final/protocol.py',e.REPO/'members/kranina/final_ppr/ppr.py']},
        data_sha256={n:e.hashlib.sha256((Path(cfg['data_dir'])/n).read_bytes()).hexdigest() for n in ['transactions.csv','asset_information.csv','customer_information.csv','close_prices.csv']})
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and json.loads(out.read_text())!=obj:raise ValueError('Refusing to overwrite changed inputs')
    out.write_text(json.dumps(obj,indent=2)+'\n')

def evaluate(bundle_path,run,out,partial):
    bundle=json.loads(bundle_path.read_text());binding=json.loads((run/'binding.json').read_text())
    if binding['input_sha256']!=e.hashlib.sha256(bundle_path.read_bytes()).hexdigest():raise ValueError('Input mismatch')
    saved=json.loads((run/'responses.json').read_text())
    if saved['binding_sha256']!=e.hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest():raise ValueError('Response binding mismatch')
    manifest=json.loads((run/'manifest.json').read_text())
    if not manifest['complete'] and not partial:raise ValueError('Incomplete inference; --allow-partial is smoke-only')
    cfg=bundle['config'];D=e.Data(cfg['data_dir'])
    for n,sha in bundle['data_sha256'].items():
        if e.hashlib.sha256((Path(cfg['data_dir'])/n).read_bytes()).hexdigest()!=sha:raise ValueError('Data changed')
    for name,sha in bundle['source_sha256'].items():
        if e.hashlib.sha256((e.REPO/name).read_bytes()).hexdigest()!=sha:raise ValueError('Scoring source changed')
    rows=saved['responses']
    if len(rows)!=len(cfg['users']) or {r['user_id'] for r in rows}!=set(cfg['users']):raise ValueError('Response coverage mismatch')
    predictions,W,ctx=e.predict(D,cfg['cutoff'],cfg['users'],{r['user_id']:r['weights'] for r in rows})
    records,metrics=e.evaluate(D,cfg['cutoff'],cfg['horizon_days'],cfg['users'],predictions,ctx['elig'])
    delta=[]
    for uid in cfg['users']:
        v={r['method']:r['ndcg_at_10'] for r in records if r['user_id']==uid}
        delta.append(dict(user_id=uid,delta=v['D_cf_repeat']-v['C_cf_repeat']))
    x=np.array([r['delta'] for r in delta]);rng=np.random.default_rng(42)
    boot=np.concatenate([x[rng.integers(0,len(x),(min(1000,20000-i),len(x)))].mean(1) for i in range(0,20000,1000)])
    out.mkdir(parents=True,exist_ok=False)
    def dump(n,v):(out/n).write_text(json.dumps(v,indent=2)+'\n')
    dump('metrics.json',dict(scope='PARTIAL teaching smoke; unattempted users numeric fallback' if not manifest['complete'] else cfg['purpose'],methods=metrics,
        paired=dict(mean_delta=float(x.mean()),wins=int((x>1e-12).sum()),ties=int((abs(x)<=1e-12).sum()),losses=int((x< -1e-12).sum()),ci95=np.quantile(boot,[.025,.975]).tolist(),resamples=20000,seed=42)))
    dump('inference_manifest.json',manifest)
    dump('predictions.json',predictions)
    for name,rr in [('per_user.csv',records),('paired_D_minus_C.csv',delta)]:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)

if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('--config',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=s.add_parser('evaluate');a.add_argument('--input',type=Path,required=True);a.add_argument('--run',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.config,a.output)
    else:evaluate(a.input,a.run,a.output,a.allow_partial)

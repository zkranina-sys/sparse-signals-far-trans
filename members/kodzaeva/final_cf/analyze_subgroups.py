"""Exploratory saved-prediction analysis; never imports model/scorer or changes originals."""
import argparse,csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
B,C,D='B_cf','C_cf_repeat','D_cf_repeat'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ndcg(ids,truth):
    dcg=math.fsum(1/math.log2(k+2) for k,a in enumerate(ids) if a in truth)
    ideal=math.fsum(1/math.log2(k+2) for k in range(min(10,len(truth))))
    return dcg/ideal if ideal else 0.
def stats(users,truth,pred):
    n=len(users)
    if not n:return dict(users=0,nonempty_truth=0,means=None,paired=None)
    values={m:np.array([ndcg(pred[u][m],truth[u]) for u in users]) for m in [B,C,D]};delta=values[D]-values[C];rng=np.random.default_rng(42)
    boot=np.concatenate([delta[rng.integers(0,n,(min(1000,20000-i),n))].mean(1) for i in range(0,20000,1000)])
    return dict(users=n,nonempty_truth=sum(bool(truth[u]) for u in users),means={m:float(v.mean()) for m,v in values.items()},paired=dict(delta=float(delta.mean()),wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum()),ci95=np.quantile(boot,[.025,.975]).tolist()))
def run(output):
    bundle=load(HERE/'outputs/d500_input.json');users=bundle['config']['users'];cut=bundle['config']['cutoff'];end=bundle['config']['end_exclusive'];data=Path(bundle['config']['data_dir'])
    assert len(users)==len(set(users))==500
    assert sha(data/'transactions.csv')==bundle['data_sha256']['transactions.csv']
    pred=load(HERE/'outputs/d500_metrics/predictions.json');history={r['user_id']:set(r['labels'].values()) for r in bundle['rows']}
    eligible=set(load(HERE/'outputs/teaching_smoke_final/eligible_assets.json'))
    assert len(eligible)==767
    truth=defaultdict(set);seen=set();allowed=set(users)
    with (data/'transactions.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=tuple(sorted(r.items()))
            if key in seen:continue
            seen.add(key)
            if int(r['transactionID'])>=0 and r['transactionType']=='Buy' and r['ISIN'] in eligible and r['customerID'] in allowed and cut<=r['timestamp'][:10]<end:truth[r['customerID']].add(r['ISIN'])
    # Check all-user recomputation against already verified aggregate, not a new experiment.
    allstats=stats(users,truth,pred);saved=load(HERE/'results/hw9_500/metrics.json')['methods']
    for m in [B,C,D]:assert abs(allstats['means'][m]-saved[m]['ndcg_at_10'])<1e-12
    groups={name:[u for u in users if lo<=len(history[u])<=hi] for name,lo,hi in [('0-3',0,3),('4-7',4,7),('8-15',8,15),('16+',16,10**9)]}
    length={k:stats(v,truth,pred) for k,v in groups.items()}
    repeat={u:truth[u]&history[u] for u in users};new={u:truth[u]-history[u] for u in users}
    types={}
    for name,t in [('repeat',repeat),('new',new)]:
        types[name]=dict(truth_assets=sum(len(t[u]) for u in users),all500=stats(users,t,pred),conditional_nonempty=stats([u for u in users if t[u]],t,pred))
    # Static compatibility check: original runner/helpers still match historical cache bindings.
    binding=load(HERE/'outputs/d500_run/binding.json');cache=list((HERE/'outputs/d500_run/cache').glob('*.json'))
    assert sha(HERE/'historical/user_encoder.py')==binding['runner_sha256']
    assert sha(HERE/'historical/hw9_encoder.py')==binding['hw9_sha256']
    assert sha(HERE/'outputs/d500_input.json')==binding['input_sha256']
    assert len(cache)==160
    for p in cache:
        r=load(p);assert r['descriptor']['binding']==binding
        canonical=json.dumps(r['descriptor'],sort_keys=True,separators=(',',':'),ensure_ascii=True)
        assert hashlib.sha256(canonical.encode()).hexdigest()==p.stem
        assert hashlib.sha256(r['raw_output'].encode()).hexdigest()==r['raw_output_sha256']
    result=dict(analysis='exploratory; unadjusted subgroup intervals; no tuning or new inference',bootstrap=dict(resamples=20000,seed=42,method='paired user percentile 2.5/97.5'),length_definition='distinct retained eligible historical Buy assets',length_groups=length,truth_type_definition='Repeat = eligible truth intersect pre-cut Buy history; new = eligible truth minus history. Original Top10 remains unchanged. Binary nDCG uses category-specific relevance and category-specific IDCG. all500 includes zero for no category truth; conditional_nonempty uses only users with that category truth. Category nDCGs are not additive.',truth_types=types,historical_compatibility=dict(original_runner_sha256=binding['runner_sha256'],helper_sha256=binding['hw9_sha256'],completed_cache_records=160,static_checks_passed=True,note='No runner executed; no new inference. Keep original bundle and run directory unchanged.'))
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)

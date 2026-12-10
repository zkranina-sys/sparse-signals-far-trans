"""Group reporting only; leaves scorer and original evaluator unchanged."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
import d_pipeline as d

def summarize(records,users,status):
    rr=[r for r in records if r['user_id'] in users]
    if not users:return dict(users=0,methods={},paired=None,fallback_counts={})
    methods={m:d.e.baseline.aggregate([r for r in rr if r['method']==m]) for m in sorted({r['method'] for r in rr})}
    values={(r['user_id'],r['method']):float(r['ndcg_at_10']) for r in rr}
    x=np.array([values[u,'D_cf_repeat']-values[u,'C_cf_repeat'] for u in users]);rng=np.random.default_rng(42)
    boot=np.concatenate([x[rng.integers(0,len(x),(min(1000,20000-i),len(x)))].mean(1) for i in range(0,20000,1000)])
    return dict(users=len(users),methods=methods,paired=dict(mean_delta=float(x.mean()),wins=int((x>1e-12).sum()),ties=int((abs(x)<=1e-12).sum()),losses=int((x< -1e-12).sum()),ci95=np.quantile(boot,[.025,.975]).tolist(),resamples=20000,seed=42),fallback_counts=dict(Counter(status[u] for u in users)))

def run(a):
    bundle=json.loads(a.input.read_text());users=bundle['config']['users'];teaching=json.loads(a.teaching_input.read_text())['config']['users']
    assert len(users)==500 and len(set(users))==500 and len(teaching)==100 and set(teaching)<=set(users)
    d.evaluate(a.input,a.run,a.output,False)
    records=list(csv.DictReader((a.output/'per_user.csv').open()))
    for r in records:r['ndcg_at_10']=float(r['ndcg_at_10']);r['relevant_count']=int(r['relevant_count'])
    nonempty={r['user_id'] for r in records if r['relevant_count']>0};extra=[u for u in users if u not in set(teaching)]
    assert len(extra)==400
    responses=json.loads((a.run/'responses.json').read_text())['responses'];status={r['user_id']:r['status'] for r in responses}
    groups={'all_500':users,'additional_400':extra,'nonempty_500':[u for u in users if u in nonempty],'nonempty_additional_400':[u for u in extra if u in nonempty]}
    (a.output/'group_metrics.json').write_text(json.dumps({k:summarize(records,v,status) for k,v in groups.items()},indent=2)+'\n')
    migration=json.loads((a.run/'cache_migration.json').read_text())
    imported={r['target_key'] for r in migration['entries']}
    journal=[json.loads(l) for l in (a.run/'events.jsonl').read_text().splitlines() if l.strip()]
    manifest=json.loads((a.run/'manifest.json').read_text())
    report=dict(status_counts=dict(Counter(status.values())),imported_requests=len(imported),latest_process=manifest,
        generation_begin_attempts=sum(r.get('event')=='generation_begin' for r in journal),infrastructure_failure_events=sum(r.get('status')=='infrastructure_fallback' for r in journal),
        imported_recorded_generation_seconds=sum(r.get('generation_seconds',0) for r in responses if r.get('cache_key') in imported),
        new_unique_recorded_generation_seconds=sum(r.get('generation_seconds',0) for r in responses if r.get('cache_key') not in imported),
        runtime_note='Recorded generation time counts each final request once; imported time was spent in teaching100, not this run. latest_process elapsed excludes earlier resume processes; external time -p log records each process walltime. Interrupted uncaptured generation time is unavailable.')
    (a.output/'fallback_runtime.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['input','teaching-input','run','output']:p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())

"""Classical repeat-aware CF. Prediction has no access to future labels."""
import argparse, copy, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import baseline_starter as baseline
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'members/kranina/final_ppr'))
sys.path.insert(0, str(REPO / 'final'))
from protocol import Data, day
from ppr import _build_cobuy


def numeric_weights(D, ctx, users):
    W = np.zeros((len(users), ctx['A']), dtype=float)
    for j, uid in enumerate(users):
        b = ctx['pb'][ctx['pb'].u == D.uidx[uid]]
        for a, g in b.groupby('a'):
            W[j, a] = len(g) * np.exp(-(ctx['c'] - g.day.max()) / 90.0)
    sums = W.sum(1, keepdims=True)
    return np.divide(W, sums, out=np.zeros_like(W), where=sums > 0)


def predict(D, cutoff, users, llm_weights=None):
    """Optional validated asset-ID weights change CF only; repeat stays numerical."""
    ctx = _build_cobuy(D, cutoff)
    W = numeric_weights(D, ctx, users)
    V = W.copy()
    if llm_weights is not None:
        if set(llm_weights) - set(users):
            raise ValueError('Unknown LLM user')
        for j, uid in enumerate(users):
            if uid not in llm_weights:  # missing response -> numerical identity
                continue
            values = llm_weights[uid]
            allowed = {D.assets[a] for a in np.flatnonzero(W[j])}
            if set(values) != allowed:
                raise ValueError('LLM weights must cover exactly retained history')
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError('Invalid LLM weight')
            if not sum(values.values()) > 0:
                raise ValueError('Zero LLM total')
            V[j] = 0
            for asset, value in values.items():
                V[j, D.aidx[asset]] = value / sum(values.values())
    eligible = [D.assets[a] for a in np.flatnonzero(ctx['elig'])]
    history = {}
    events = {}
    for uid in users:
        u = D.uidx[uid]
        b = ctx['pb'][ctx['pb'].u == u]
        history[uid] = {D.assets[int(a)]: len(g) for a, g in b.groupby('a')}
        events[uid] = [(str(np.datetime64('2018-01-01') + np.timedelta64(int(r.day), 'D')), D.assets[int(r.a)], 'Buy' if r.buy else 'Sell')
                       for r in ctx['past'][ctx['past'].u == u].itertuples() if r.buy or r.sell]
    pop = dict(zip(D.assets, ctx['UI'].sum(0).astype(float)))
    contexts = {u: {'eligible_asset_ids': eligible} for u in users}
    recent = baseline.recency_rankings(contexts, pop, events)
    features = {D.assets[a]: baseline.tokens(row) for a, row in ((D.aidx[i], r) for i, r in ctx['meta'].iterrows())}
    out = {}
    cf = W @ ctx['S']
    custom_cf = V @ ctx['S']
    for j, uid in enumerate(users):
        def rank(scores):
            scores = {a: float(scores.get(a, 0)) for a in eligible}
            if not any(scores.values()):
                scores = {a: pop[a] for a in eligible}
            return baseline.validate_ranking(baseline.order(scores)[:10], eligible)
        cbf = baseline.content_scores(history[uid], features)
        out[uid] = dict(recent[uid], popularity=rank(pop), cbf=rank(cbf),
                        B_cf=rank(dict(zip(D.assets, cf[j]))),
                        C_cf_repeat=rank(dict(zip(D.assets, .5 * cf[j] + .5 * W[j]))))
        if llm_weights is not None:
            out[uid]['D_cf_repeat'] = rank(dict(zip(D.assets, .5 * custom_cf[j] + .5 * W[j])))
    return out, W, ctx


def evaluate(D, cutoff, horizon, users, predictions, eligible):
    # This is the only future-label access; never passed into predict().
    f = D.tx[(D.tx.day >= day(cutoff)) & (D.tx.day < day(cutoff) + horizon) & D.tx.buy]
    truth = {u: set(D.assets[int(a)] for a in f[f.u == D.uidx[u]].a if eligible[int(a)]) for u in users}
    records = []
    for uid in users:
        for method, ranking in predictions[uid].items():
            records.append(dict(user_id=uid, method=method, relevant_count=len(truth[uid]), ndcg_at_10=baseline.ndcg10(ranking, truth[uid])))
    return records, {m: baseline.aggregate([r for r in records if r['method'] == m]) for m in records_methods(records)}


def records_methods(records):
    return sorted({r['method'] for r in records})


def run(config, output, check=False):
    cfg = json.loads(Path(config).read_text())
    if cfg.get('purpose') not in ('teaching_smoke_test', 'development'):
        raise ValueError('Purpose must explicitly identify teaching_smoke_test or development')
    users = cfg['users']
    assert len(users) == len(set(users)) and users
    assert cfg['horizon_days'] > 0
    D = Data(cfg['data_dir'])
    predictions, W, ctx = predict(D, cfg['cutoff'], users)
    assert np.isfinite(W).all() and (W >= 0).all()
    assert np.allclose(W.sum(1), np.where(W.any(1), 1, 0))
    assert np.allclose(np.diag(ctx['S']), 0) and np.isfinite(ctx['S']).all()
    assert (ctx['past'].day < day(cfg['cutoff'])).all()
    checks = dict(weights=True, diagonal_zero=True, past_only=True, top10=True)
    if check:
        truncated = copy.copy(D)
        truncated.tx = D.tx[D.tx.day < day(cfg['cutoff'])].copy()
        truncated.ai = D.ai[D.ai.day < day(cfg['cutoff'])].copy()
        truncated.ci = D.ci[D.ci.day < day(cfg['cutoff'])].copy()
        p2, w2, c2 = predict(truncated, cfg['cutoff'], users)
        assert predictions == p2
        np.testing.assert_array_equal(W, w2)
        np.testing.assert_array_equal(ctx['S'], c2['S'])
        identity = {u: {D.assets[a]: float(W[j,a]) for a in np.flatnonzero(W[j])} for j,u in enumerate(users) if W[j].any()}
        pd, _, _ = predict(D, cfg['cutoff'], users, identity)
        assert all(pd[u]['D_cf_repeat'] == predictions[u]['C_cf_repeat'] for u in users)
        checks.update(future_truncation_invariance=True, llm_identity_equals_C=True)
    records, metrics = evaluate(D, cfg['cutoff'], cfg['horizon_days'], users, predictions, ctx['elig'])
    # Reuse frozen teaching baseline rankings as a regression oracle.
    if cfg.get('baseline_predictions'):
        expected = {}
        for r in baseline.rows(Path(cfg['baseline_predictions'])):
            expected.setdefault((r['user_id'],r['method']), []).append(r['ISIN'])
        for u in users:
            for m in ['latest_buy','latest_buy_or_sell','popularity','cbf']:
                assert predictions[u][m] == expected[(u,m)], (u,m)
        checks['four_frozen_baselines_exact_match'] = True
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    def dump(name, obj): (output/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
    dump('config.json', cfg)
    dump('metrics.json', metrics)
    dump('checks.json', checks)
    dump('weights.json', {u:{D.assets[a]:float(W[j,a]) for a in np.flatnonzero(W[j])} for j,u in enumerate(users)})
    dump('eligible_assets.json', [D.assets[a] for a in np.flatnonzero(ctx['elig'])])
    with (output/'per_user.csv').open('w') as s:
        writer=csv.DictWriter(s,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    with (output/'predictions.csv').open('w') as s:
        writer=csv.writer(s);writer.writerow(['method','user_id','rank','ISIN'])
        for u in users:
            for m, ids in predictions[u].items():
                writer.writerows((m,u,k,a) for k,a in enumerate(ids,1))
    import importlib.metadata as md
    sources=[Path(__file__), HERE/'baseline_starter.py', REPO/'final/protocol.py', REPO/'members/kranina/final_ppr/ppr.py']
    dump('provenance.json',dict(team_commit='6eb3e292dc3f6e3cb52e8886672ded6c199a2d4a', source_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, data_sha256={n:hashlib.sha256((Path(cfg['data_dir'])/n).read_bytes()).hexdigest() for n in ['transactions.csv','asset_information.csv','customer_information.csv','close_prices.csv']}, python=sys.version, dependencies={p:md.version(p) for p in ['numpy','pandas']}, parameters=dict(decay_days=90,alpha=.5,weights='buy_count * exp(-last_buy_age/90); sum=1',cf='W @ S',repeat='W',score_normalization='none',tie_break='ISIN ascending',exclude_seen=False)))
    print(json.dumps({'checks':checks,'metrics':metrics},indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--check',action='store_true')
    a=p.parse_args();run(a.config,a.output,a.check)

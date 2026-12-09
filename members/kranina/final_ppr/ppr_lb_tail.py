"""Step 1d: latest-buy + tail (no ranker training). 

For each dev cutoff, all warm users (denominator n_warm as in Vlad),
nDCG@10 with 60-day horizon:
- list = user's own assets ordered by latest buy, remaining slots to 10 filled by NEW assets by tail score desc.
- tails: a_pop (==latest_buy), g_cobuy_pop30 (==lb+rule_tail), ppr_co a=0.3,
  tfidf_rare b=1, qwen_rare b=1, tfidf a=0.5 b=1, qwen a=0.3 b=1.

Sanity: latest_buy and lb+rule_tail must match dev_llm_*.json.
Saves members/kranina/final_ppr/outputs/ppr_lb_tail.json (aggregates only).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
FINAL = _Path(__file__).resolve().parents[3] / 'final'  # Vlad's final/ (protocol, features, text)
_sys.path.append(str(FINAL))  # own folder first, then final/

import json
from pathlib import Path

import numpy as np

from protocol import Data, VAL_CUTOFFS, day, HORIZON, ndcg_by_group, boot_ci, sign_test
import features
from ppr import _build_cobuy, _text_knn, _restart_vector, _row_normalize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
K = 10
N_ITER = 30
BATCH = 256


def _rank_desc(score):
    order = np.argsort(-score, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(score.shape[1])[None, :], axis=1)
    return rank


def build_base(D: Data, cutoff: str):
    """Build warm-user base: own-order, tail generator scores, truth, counts."""
    c, A = day(cutoff), len(D.assets)
    meta = D.asof(D.ai, "ISIN", c)
    elig = np.zeros(A, bool)
    elig[[D.aidx[a] for a in meta.index]] = True
    elig &= D.first_price_day < c

    tx = D.tx[elig[D.tx.a.to_numpy()]]
    past = tx[tx.day < c]
    pb = past[past.buy]
    nU = len(D.users)
    UI = np.zeros((nU, A), np.float32)
    UI[pb.u.to_numpy(), pb.a.to_numpy()] = 1.0
    warm = np.flatnonzero(UI.any(1))

    # truth for warm users
    fut = tx[(tx.day >= c) & (tx.day < c + HORIZON) & tx.buy]
    sel = warm
    n = len(sel)
    loc = np.full(nU, -1)
    loc[sel] = np.arange(n)
    f = fut[loc[fut.u.to_numpy()] >= 0]
    truth = np.zeros((n, A), bool)
    truth[loc[f.u.to_numpy()], f.a.to_numpy()] = True
    tn = truth.sum(1)

    # own recency
    b = pb[loc[pb.u.to_numpy()] >= 0]
    bu, ba, bage = loc[b.u.to_numpy()], b.a.to_numpy(), (c - b.day.to_numpy()).astype(float)
    own = np.zeros((n, A), bool)
    own[bu, ba] = True
    last = np.full((n, A), np.inf)
    np.minimum.at(last, (bu, ba), bage)

    # pop / cobuy for tail baselines
    pop = UI.sum(0).astype(float)
    co = (UI.T @ UI).astype(float)
    dg = np.sqrt(np.diag(co)) + 1e-9
    S = co / np.outer(dg, dg)
    np.fill_diagonal(S, 0.0)
    popw30 = np.bincount(pb[pb.day >= c - 30][["u", "a"]].drop_duplicates().a, minlength=A).astype(float)
    R = np.where(own, np.exp(-last / 90.0), 0.0)
    cobuy_r = R @ S

    blocked = own | ~elig[None, :]

    # tail scores (higher = better)
    tail_a_pop = np.where(blocked, -np.inf, pop[None, :])
    tail_g_cobuy_pop30 = np.where(blocked, -np.inf, cobuy_r * np.log1p(popw30)[None, :] + 1e-9 * pop[None, :])

    # own ranking: latest buy first (smaller last_age => better). Use -last_age.
    own_score = np.where(own, -last, -np.inf)

    return {
        "cutoff": cutoff,
        "c": c,
        "A": A,
        "sel": sel,
        "n": n,
        "n_warm": int(len(warm)),
        "n_buyers": int((tn > 0).sum()),
        "truth": truth,
        "truth_n": tn.astype(np.int16),
        "own": own,
        "blocked": blocked,
        "elig": elig,
        "own_score": own_score,
        "tails": {
            "a_pop": tail_a_pop.astype(np.float32),
            "g_cobuy_pop30": tail_g_cobuy_pop30.astype(np.float32),
        },
        "S": S.astype(np.float32),
        "UI": UI,
        "pb": pb,
        "meta": meta,
    }


def ppr_tail_scores(D: Data, base: dict, variant: str, alpha: float, beta: float, rare: bool):
    """Compute PPR scores for warm users; return as tail score matrix (blocked=-inf)."""
    ctx = _build_cobuy(D, base["cutoff"])
    A = ctx["A"]
    elig = ctx["elig"]
    sel = base["sel"]
    S = ctx["S"].astype(np.float32).copy()
    T = _text_knn(D, ctx["meta"], elig, variant=("co" if variant == "co" else variant), k=K).astype(np.float32)

    if variant == "co":
        M = S
    elif rare:
        UI = ctx["UI"]
        co = (UI.T @ UI).astype(np.float32)
        co_buy_count = (co.sum(axis=1) - np.diag(co)).astype(np.float32)
        co_buy_count = np.maximum(co_buy_count, 0.0)
        w = (beta / (1.0 + co_buy_count)).astype(np.float32)
        w[~elig] = 0.0
        ws = np.sqrt(w, dtype=np.float32)
        T2 = (T * ws[None, :]) * ws[:, None]
        M = S + T2
    else:
        M = S + np.float32(beta) * T

    M[~elig] = 0.0
    M[:, ~elig] = 0.0
    np.fill_diagonal(M, 0.0)
    P = _row_normalize(M)
    R = _restart_vector(D, ctx["pb"], np.asarray(sel), ctx["c"], A)

    scores = np.zeros((len(sel), A), np.float32)
    for i0 in range(0, len(sel), BATCH):
        X = R[i0:i0 + BATCH].copy()
        Rb = R[i0:i0 + BATCH]
        for _ in range(N_ITER):
            X = alpha * Rb + (1.0 - alpha) * (X @ P)
        scores[i0:i0 + BATCH] = X
    scores[:, ~elig] = 0.0
    scores[base["blocked"]] = -np.inf
    return scores


def ndcg_for_list(base: dict, tail_scores: np.ndarray, k: int = 10):
    """Build top-k list: own by latest-buy first, then tail by score; compute per-user nDCG."""
    own_score = base["own_score"]
    own = base["own"]
    blocked = base["blocked"]
    n, A = own.shape

    # rank own by recency (latest buy = highest -last_age)
    own_rank = _rank_desc(np.where(own, own_score, -np.inf))  # 0 = best among own
    own_count = own.sum(1)

    # rank tail among non-blocked
    tail_rank = _rank_desc(np.where(blocked, -np.inf, tail_scores))

    # position in combined list: own items keep their own_rank; tail items start after own_count
    # we want top-k items by combined priority
    # combined score: for own, big + (-own_rank); for tail, -tail_rank
    big = 10**6
    combined = np.full((n, A), -np.inf, dtype=np.float32)
    combined[own] = (big - own_rank[own]).astype(np.float32)
    # tail only where not blocked
    tail_mask = ~blocked
    combined[tail_mask] = (-tail_rank[tail_mask]).astype(np.float32)
    # but own should always beat tail (big ensures this since tail_rank >=0)

    # get top-k per user
    # argpartition
    kk = min(k, A)
    part = np.argpartition(-combined, kth=kk - 1, axis=1)[:, :kk]
    row = np.arange(n)[:, None]
    part_scores = combined[row, part]
    ord_ = np.argsort(-part_scores, axis=1, kind="stable")
    topk = part[row, ord_]

    # compute ndcg@10 manually (same as protocol)
    # relevance = truth
    truth = base["truth"]
    tn = base["truth_n"].astype(int)
    gains = truth[np.arange(n)[:, None], topk].astype(np.float32)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (gains * discounts[None, :]).sum(1)
    # ideal
    ideal = np.zeros(n, np.float32)
    for i in range(n):
        m = min(int(tn[i]), k)
        if m > 0:
            ideal[i] = (1.0 / np.log2(np.arange(2, m + 2))).sum()
    ndcg = np.where(ideal > 0, dcg / ideal, 0.0).astype(np.float32)
    return ndcg


def eval_tail(base, tail_scores, name):
    ndcg = ndcg_for_list(base, tail_scores, k=10)
    n_warm = base["n_warm"]
    n_buyers = base["n_buyers"]
    buyers = base["truth_n"] > 0
    return {
        "name": name,
        "n_warm": n_warm,
        "n_buyers": n_buyers,
        "ndcg_all": float(ndcg.sum() / n_warm),
        "ndcg_buyers": float(ndcg[buyers].mean()) if buyers.any() else 0.0,
    }, ndcg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()

    # load vlad refs
    vlad = {}
    for cutoff in VAL_CUTOFFS:
        p = FINAL / "outputs" / f"dev_llm_{cutoff}.json"
        vlad[cutoff] = json.loads(p.read_text(encoding="utf-8"))

    tails_spec = [
        ("a_pop", None),
        ("g_cobuy_pop30", None),
        ("ppr_co_a0.3", dict(variant="co", alpha=0.3, beta=0.0, rare=False)),
        ("tfidf_rare_b1_a0.3", dict(variant="tfidf", alpha=0.3, beta=1.0, rare=True)),
        ("qwen_rare_b1_a0.3", dict(variant="qwen", alpha=0.3, beta=1.0, rare=True)),
        ("tfidf_a0.5_b1.0", dict(variant="tfidf", alpha=0.5, beta=1.0, rare=False)),
        ("qwen_a0.3_b1.0", dict(variant="qwen", alpha=0.3, beta=1.0, rare=False)),
    ]

    per_cutoff = []
    ndcg_store = {}  # (cutoff, name) -> ndcg vector

    for cutoff in VAL_CUTOFFS:
        print(f"\n=== {cutoff} ===", flush=True)
        base = build_base(D, cutoff)
        print(f"  warm={base['n_warm']} buyers={base['n_buyers']}", flush=True)

        # sanity refs
        ref_lb = vlad[cutoff]["methods"]["latest_buy"]["all"]
        ref_rule = vlad[cutoff]["methods"]["lb+rule_tail"]["all"]

        for name, spec in tails_spec:
            if name == "a_pop":
                tail = base["tails"]["a_pop"]
            elif name == "g_cobuy_pop30":
                tail = base["tails"]["g_cobuy_pop30"]
            else:
                tail = ppr_tail_scores(D, base, **spec)
            row, ndcg = eval_tail(base, tail, name)
            row["cutoff"] = cutoff
            row["n_warm_ref_vlad"] = vlad[cutoff]["n_warm"]
            row["n_buyers_ref_vlad"] = vlad[cutoff]["n_buyers"]
            per_cutoff.append(row)
            ndcg_store[(cutoff, name)] = ndcg
            print(f"  {name:25s} all={row['ndcg_all']:.5f} buyers={row['ndcg_buyers']:.5f}", flush=True)

            # sanity
            if name == "a_pop":
                diff = abs(row["ndcg_all"] - ref_lb)
                row["sanity_vs_vlad_latest_buy"] = diff
                print(f"    sanity vs vlad latest_buy: {row['ndcg_all']:.8f} vs {ref_lb:.8f} diff={diff:.2e}", flush=True)
                if diff > 1e-6:
                    raise SystemExit(f"SANITY FAIL {cutoff} a_pop diff={diff}")
            if name == "g_cobuy_pop30":
                diff = abs(row["ndcg_all"] - ref_rule)
                row["sanity_vs_vlad_lb_rule_tail"] = diff
                print(f"    sanity vs vlad lb+rule_tail: {row['ndcg_all']:.8f} vs {ref_rule:.8f} diff={diff:.2e}", flush=True)
                if diff > 1e-6:
                    raise SystemExit(f"SANITY FAIL {cutoff} g_cobuy_pop30 diff={diff}")

    # summaries and paired diffs (per warm user, across all 5 cutoffs pooled as mean of per-cutoff diffs? no - need bootstrap)
    # We'll report per-cutoff diffs and also pooled diff over concatenated warm users across cutoffs.
    def pooled_diff(name_a, name_b):
        # concatenate per-user diffs across cutoffs; denominator = total warm users
        diffs = []
        n_warm_total = 0
        for cutoff in VAL_CUTOFFS:
            a = ndcg_store[(cutoff, name_a)]
            b = ndcg_store[(cutoff, name_b)]
            d = a - b
            diffs.append(d)
            n_warm_total += len(d)
        diff_all = np.concatenate(diffs)
        mean_diff = float(diff_all.sum() / n_warm_total)  # = mean over all warm users
        # bootstrap over pooled warm users (each contributes a diff; zeros included)
        # boot_ci in protocol expects diff for buyers only and n_users total; but easier to bootstrap mean directly
        # We'll follow protocol.boot_ci: resample from diff array (buyers only?) NO.
        # protocol.boot_ci takes (diff, n_users) where diff is per-buyer diff and n_users is n_warm.
        # It computes w @ diff / n_users. So diff should be over buyers (nonzero contributors) and n_users=n_warm.
        # But easier: pass diff_all over all warm users and n_users = len(diff_all).
        lo, hi = boot_ci(diff_all, len(diff_all), reps=10000, seed=0)
        # also sign test over nonzero diffs
        nz = diff_all[diff_all != 0]
        pos, neg, p = sign_test(nz)
        # per-cutoff diffs
        per = []
        wins = losses = ties = 0
        for cutoff in VAL_CUTOFFS:
            a = ndcg_store[(cutoff, name_a)]
            b = ndcg_store[(cutoff, name_b)]
            d = float((a - b).sum() / len(a))
            per.append({"cutoff": cutoff, "diff_all": d})
            if d > 1e-12: wins += 1
            elif d < -1e-12: losses += 1
            else: ties += 1
        return {
            "a": name_a, "b": name_b,
            "mean_diff_all_pooled": mean_diff,
            "ci95_pooled": [lo, hi],
            "sign_pos": pos, "sign_neg": neg, "sign_p": p,
            "per_cutoff": per,
            "wins": wins, "losses": losses, "ties": ties,
        }

    comparisons = [
        pooled_diff("qwen_a0.3_b1.0", "tfidf_a0.5_b1.0"),  # qwen normal vs tfidf normal (best-step1 params)
        pooled_diff("qwen_rare_b1_a0.3", "tfidf_rare_b1_a0.3"),  # rare vs rare
        pooled_diff("ppr_co_a0.3", "g_cobuy_pop30"),  # ppr_co vs lb+rule_tail
        pooled_diff("qwen_rare_b1_a0.3", "g_cobuy_pop30"),
        pooled_diff("tfidf_rare_b1_a0.3", "g_cobuy_pop30"),
        pooled_diff("qwen_a0.3_b1.0", "g_cobuy_pop30"),
        pooled_diff("tfidf_a0.5_b1.0", "g_cobuy_pop30"),
        pooled_diff("qwen_rare_b1_a0.3", "ppr_co_a0.3"),
    ]

    # compact summary table
    summary = []
    names = [s[0] for s in tails_spec]
    for name in names:
        rows = [r for r in per_cutoff if r["name"] == name]
        summary.append({
            "name": name,
            "mean_ndcg_all_over_5_cutoffs": float(np.mean([r["ndcg_all"] for r in rows])),
            "per_cutoff": {r["cutoff"]: r["ndcg_all"] for r in rows},
        })

    result = {
        "meta": {
            "note": "Step 1d: Latest-buy own items first, remaining slots to 10 filled by NEW assets by tail score desc. All warm users, denominator n_warm. Horizon 60 days. No ranker training. Sanity: a_pop==latest_buy and g_cobuy_pop30==lb+rule_tail vs dev_llm_*.json.",
            "cutoffs": VAL_CUTOFFS,
            "k": 10,
            "horizon_days": HORIZON,
            "tails": [s[0] for s in tails_spec],
        },
        "per_cutoff": per_cutoff,
        "summary": summary,
        "comparisons": comparisons,
    }
    out_path = OUT / "ppr_lb_tail.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)

    print("\n=== PER CUTOFF (nDCG@10 all) ===")
    header = ["cutoff"] + names
    print(" | ".join(header))
    for cutoff in VAL_CUTOFFS:
        vals = [cutoff]
        for name in names:
            r = [x for x in per_cutoff if x["cutoff"]==cutoff and x["name"]==name][0]
            vals.append(f"{r['ndcg_all']:.5f}")
        print(" | ".join(vals))

    print("\n=== COMPARISONS (pooled over 5 cutoffs, all warm users) ===")
    for c in comparisons:
        print(f"{c['a']} - {c['b']}: diff={c['mean_diff_all_pooled']:+.6f} CI95={c['ci95_pooled']} wins/losses/ties={c['wins']}/{c['losses']}/{c['ties']}")
        for p in c["per_cutoff"]:
            print(f"  {p['cutoff']}: {p['diff_all']:+.6f}")


if __name__ == "__main__":
    main()

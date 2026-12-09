"""Budgeted recall check (step 1b): compare variants at equal added-candidate budget.

For each dev cutoff and each variant, take exactly N new candidates per user:
best by PPR (not already in Vlad's candidates). N = 2,5,10.
Control: vlad_deeper = next N candidates from Vlad's 6 generators beyond top-20,
round-robin over generators, no duplicates, not already in Vlad candidates.

Vlad code is not modified; generator logic is mirrored from features.build.

Output: members/kranina/final_ppr/outputs/ppr_recall_budget.json (aggregates only).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
FINAL = _Path(__file__).resolve().parents[3] / 'final'  # Vlad's final/ (protocol, features, text)
_sys.path.append(str(FINAL))  # own folder first, then final/

import json
import time
from pathlib import Path

import numpy as np

from protocol import Data, VAL_CUTOFFS, day, HORIZON
import features
from build_cache import load as load_cache, CACHE
from ppr import ppr_scores, _build_cobuy, _text_knn, _restart_vector, _row_normalize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
K = 10
TOPN_MAX = 10
NS = [2, 5, 10]

# Selected params from step 1 full run (best by sum gain over 5 cutoffs)
BEST = {
    "co": {"alpha": 0.3, "beta": 0.0},
    "tfidf": {"alpha": 0.5, "beta": 1.0},
    "qwen": {"alpha": 0.3, "beta": 1.0},
}
# Extra fixed comparison (same alpha/beta for text variants)
FIXED = {
    "tfidf_a0.3_b1.0": {"variant": "tfidf", "alpha": 0.3, "beta": 1.0},
    "qwen_a0.3_b1.0": {"variant": "qwen", "alpha": 0.3, "beta": 1.0},
}


def load_vlad_rows(cutoff: str, D: Data = None, users=None):
    cache_path = CACHE / f"rows_{cutoff}.npz"
    if cache_path.exists():
        z, info = load_cache(cutoff)
        return z, info
    if users is None:
        rows, info = features.build(D, cutoff)
    else:
        user_ids = [D.users[u] for u in users]
        rows, info = features.build(D, cutoff, users=user_ids)
    feats = features.feature_names(rows)
    z = {
        "X": rows[feats].to_numpy(np.float32),
        "u": rows.u.to_numpy(np.int32),
        "a": rows.a.to_numpy(np.int16),
        "label": rows.label.to_numpy(np.int8),
        "truth_n": rows.truth_n.to_numpy(np.int16),
    }
    info["features"] = feats
    return z, info


def vlad_candidate_sets(z, sel_users: np.ndarray):
    sel_set = set(int(x) for x in sel_users)
    out = {int(x): set() for x in sel_users}
    mask = np.isin(z["u"], list(sel_set))
    for ui, ai in zip(z["u"][mask].tolist(), z["a"][mask].tolist()):
        out[int(ui)].add(int(ai))
    return out


def truth_new_sets(D: Data, cutoff: str, sel_users: np.ndarray):
    c = day(cutoff)
    A = len(D.assets)
    meta = D.asof(D.ai, "ISIN", c)
    elig = np.zeros(A, bool)
    elig[[D.aidx[a] for a in meta.index]] = True
    elig &= D.first_price_day < c
    tx = D.tx[elig[D.tx.a.to_numpy()]]
    past = tx[tx.day < c]
    pb = past[past.buy]
    fut = tx[(tx.day >= c) & (tx.day < c + HORIZON) & tx.buy]
    out = {}
    for uidx in sel_users.tolist():
        owned = set(pb[pb.u == uidx].a.to_numpy().astype(int).tolist())
        bought = set(fut[fut.u == uidx].a.to_numpy().astype(int).tolist())
        out[int(uidx)] = bought - owned
    return out


def _rank_desc(score):
    # mirrors features._rank_desc
    order = np.argsort(-score, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(score.shape[1])[None, :], axis=1)
    return rank


def vlad_deeper_candidates(D: Data, cutoff: str, sel_users: np.ndarray, vlad_sets: dict, max_n: int):
    """Return dict user_idx -> list of deeper candidate asset indices (ordered).

    Mirrors features.build generator logic to get rankings, then takes assets
    with rank >= 20 (deeper than top-20) in round-robin over 6 generators,
    skipping duplicates and assets already in Vlad's candidates.
    """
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

    sel = np.asarray(sel_users)
    n = len(sel)
    loc = np.full(nU, -1)
    loc[sel] = np.arange(n)

    b = pb[loc[pb.u.to_numpy()] >= 0]
    bu, ba, bage = loc[b.u.to_numpy()], b.a.to_numpy(), (c - b.day.to_numpy()).astype(float)

    own = np.zeros((n, A), bool)
    own[bu, ba] = True

    pop = UI.sum(0).astype(float)
    co = (UI.T @ UI).astype(float)
    dg = np.sqrt(np.diag(co)) + 1e-9
    S = co / np.outer(dg, dg)
    np.fill_diagonal(S, 0.0)
    popw = {}
    for win in (7, 30, 90, 365):
        r = pb[pb.day >= c - win][["u", "a"]].drop_duplicates()
        popw[win] = np.bincount(r.a, minlength=A).astype(float)

    R = np.where(own, np.exp(-np.where(own, _last_age(n, A, bu, ba, bage), np.inf) / 90), 0.0)
    cobuy, cobuy_r = own.astype(float) @ S, R @ S

    # main category for user (same as features.build)
    a_cat = np.full(A, -1)
    cb = D.codes["assetCategory"]
    for a, v in meta["assetCategory"].items():
        a_cat[D.aidx[a]] = cb[v]
    ncat = len(D.codes["assetCategory"])
    cat_cnt = np.zeros((n, ncat + 1))
    np.add.at(cat_cnt, (bu, a_cat[ba]), 1.0)
    maincat = cat_cnt[:, :ncat].argmax(1)
    in_main = (a_cat[None, :] == maincat[:, None])

    # CBF (mirrors features.build)
    keys = ("assetCategory", "assetSubCategory", "sector", "industry", "marketID")
    toks = {}
    F_rows = []
    for a in D.assets:
        if a in meta.index:
            ts = {f"{k}={meta.at[a, k].strip().casefold()}" for k in keys
                  if meta.at[a, k].strip() not in ("", "Not_Available", "nan")}
        else:
            ts = set()
        F_rows.append(ts)
        for t in ts:
            toks.setdefault(t, len(toks))
    F = np.zeros((A, max(len(toks), 1)))
    for i, ts in enumerate(F_rows):
        for t in ts:
            F[i, toks[t]] = 1 / np.sqrt(len(ts))
    cnt = np.zeros((n, A), np.float32)
    np.add.at(cnt, (bu, ba), 1.0)
    prof_vec = cnt @ F
    cbf = (prof_vec @ F.T) / np.maximum(np.linalg.norm(prof_vec, axis=1, keepdims=True), 1e-9)

    blocked = own | ~elig[None, :]

    def gen(score):
        return _rank_desc(np.where(blocked, -np.inf, score))

    gens = {
        "g_cobuy_pop30": gen(cobuy_r * np.log1p(popw[30])[None, :] + 1e-9 * pop[None, :]),
        "g_cobuy": gen(cobuy + 1e-9 * pop[None, :]),
        "g_pop30cat": gen(np.where(in_main, popw[30][None, :] + 1e-4 * pop[None, :], -1.0)),
        "g_pop": gen(np.broadcast_to(pop, (n, A))),
        "g_cbf": gen(cbf + 1e-9 * pop[None, :]),
        "g_pop30": gen(np.broadcast_to(popw[30] + 1e-4 * pop, (n, A))),
    }
    # For each generator, get ordered list of assets by rank (ascending rank = best first)
    # We need deeper than 20th place => rank >= 20
    gen_order = list(gens.keys())
    gen_lists = {}
    for name, rmat in gens.items():
        # argsort by rank for each user gives assets in rank order
        order = np.argsort(rmat, axis=1, kind="stable")
        gen_lists[name] = order  # (n, A), best first

    out = {}
    for i, uidx in enumerate(sel.tolist()):
        vset = vlad_sets[int(uidx)]
        picked = []
        seen = set(vset)
        # round-robin over generators, taking next item with rank >= 20
        # pointer per generator: index in ordered list where rank == 20 is start
        ptrs = {}
        for name in gen_order:
            order = gen_lists[name][i]
            ranks = gens[name][i]
            # find first position in order where rank >= 20
            # order is sorted by rank ascending, so position p has rank ranks[order[p]] == p
            ptrs[name] = 20  # rank 20 = 21st place, i.e. deeper than top-20 (0..19)
        # round-robin
        gi = 0
        steps_without_add = 0
        while len(picked) < max_n and steps_without_add < len(gen_order) * (A):
            name = gen_order[gi % len(gen_order)]
            gi += 1
            p = ptrs[name]
            if p >= A:
                steps_without_add += 1
                continue
            a = int(gen_lists[name][i, p])
            ptrs[name] = p + 1
            # skip if blocked/invalid or already seen
            if not np.isfinite(gens[name][i, a]):
                # blocked assets have -inf score -> rank will be at end; but we used rank matrix
                pass
            # check blocked
            if blocked[i, a]:
                steps_without_add += 1
                continue
            if a in seen:
                steps_without_add += 1
                continue
            seen.add(a)
            picked.append(a)
            steps_without_add = 0
        out[int(uidx)] = picked
    return out


def _last_age(n, A, bu, ba, bage):
    last = np.full(n * A, np.inf)
    np.minimum.at(last, bu.astype(np.int64) * A + ba, bage)
    return last.reshape(n, A)


def topn_from_scores(scores: np.ndarray, own: np.ndarray, elig: np.ndarray, vlad_sets: dict, sel_users: np.ndarray, n: int):
    """Pick top-n assets per user by score, excluding own, ineligible, and vlad candidates."""
    out = {}
    for i, uidx in enumerate(sel_users.tolist()):
        sc = scores[i].copy()
        sc[own[i]] = -np.inf
        sc[~elig] = -np.inf
        for a in vlad_sets[int(uidx)]:
            if 0 <= a < len(sc):
                sc[a] = -np.inf
        kk = min(n, np.isfinite(sc).sum())
        if kk <= 0:
            out[int(uidx)] = []
            continue
        # argpartition for top n
        cand_idx = np.flatnonzero(np.isfinite(sc))
        if len(cand_idx) <= n:
            order = cand_idx[np.argsort(-sc[cand_idx], kind="stable")]
        else:
            part = np.argpartition(-sc, kth=n - 1)[:n]
            # keep only finite
            part = part[np.isfinite(sc[part])]
            order = part[np.argsort(-sc[part], kind="stable")]
        out[int(uidx)] = [int(x) for x in order[:n]]
    return out


def ppr_scores_rare(
    D: Data,
    cutoff: str,
    sel: np.ndarray,
    variant: str,
    alpha: float = 0.3,
    beta: float = 1.0,
    k: int = 10,
    n_iter: int = 30,
    batch_size: int = 256,
) -> np.ndarray:
    """PPR with rarity-weighted text edges.

    beta_i = beta / (1 + co-buy count of asset i before cutoff).
    co-buy count = number of (user, asset i) buy events before cutoff, i.e. how
    often asset i was bought (a proxy for co-buy/popularity signal strength).
    Applied symmetrically as sqrt(beta_i * beta_j) on edge weight (keeps matrix
    non-negative and gives rare-rare edges the largest boost).
    """
    if variant not in ("tfidf", "qwen"):
        raise ValueError("rare weighting only for text variants")
    ctx = _build_cobuy(D, cutoff)
    A = ctx["A"]
    elig = ctx["elig"]
    S = ctx["S"].astype(np.float32).copy()
    T = _text_knn(D, ctx["meta"], elig, variant=variant, k=k).astype(np.float32)

    # rarity weight per asset: co-buy count = number of co-purchase user-asset co-occurrences
    # (sum of UI.T@UI row minus diagonal = how many co-buys asset i participates in).
    # This matches "у которых почти нет совместных покупок" from the task.
    UI = ctx["UI"]  # (nU, A) binary
    co = (UI.T @ UI).astype(np.float32)
    co_buy_count = (co.sum(axis=1) - np.diag(co)).astype(np.float32)
    co_buy_count = np.maximum(co_buy_count, 0.0)
    w = (beta / (1.0 + co_buy_count)).astype(np.float32)
    w[~elig] = 0.0
    # symmetric scaling: edge (i,j) scaled by sqrt(w_i*w_j)
    ws = np.sqrt(w, dtype=np.float32)
    T = (T * ws[None, :]) * ws[:, None]

    M = S + T
    M[~elig] = 0.0
    M[:, ~elig] = 0.0
    np.fill_diagonal(M, 0.0)
    P = _row_normalize(M)
    R = _restart_vector(D, ctx["pb"], np.asarray(sel), ctx["c"], A)

    scores = np.zeros((len(sel), A), np.float32)
    for i0 in range(0, len(sel), batch_size):
        X = R[i0:i0 + batch_size].copy()
        Rb = R[i0:i0 + batch_size]
        for _ in range(n_iter):
            X = alpha * Rb + (1.0 - alpha) * (X @ P)
        scores[i0:i0 + batch_size] = X
    scores[:, ~elig] = 0.0
    return scores


def gain_for_picks(picks: dict, tnew_sets: dict, n: int):
    gain = 0
    users_gain = 0
    for uid, tnew in tnew_sets.items():
        g = len(set(picks.get(uid, [])[:n]) & tnew)
        gain += g
        if g > 0:
            users_gain += 1
    return gain, users_gain


def run_budget(specs, out_name, note_extra=""):
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    variants_spec = specs

    rows = []
    for cutoff in VAL_CUTOFFS:
        print(f"\n=== cutoff {cutoff} ===", flush=True)
        z, info = load_vlad_rows(cutoff, D=D, users=None)
        sel = np.unique(z["u"]).astype(np.int32)  # all users in cache/built rows (buyers)
        print(f"  buyers={len(sel)}", flush=True)

        vlad_sets = vlad_candidate_sets(z, sel)
        tnew_sets = truth_new_sets(D, cutoff, sel)
        tn = sum(len(tnew_sets[int(u)]) for u in sel)
        iv = sum(len(tnew_sets[int(u)] & vlad_sets[int(u)]) for u in sel)
        print(f"  truth_new={tn} in_vlad={iv} ({100*iv/max(tn,1):.2f}%)  [info: {info.get('truth_new')}/{info.get('truth_new_in_cand')}]", flush=True)

        # precompute own/elig for scoring mask
        ctx = _build_cobuy(D, cutoff)
        own = (ctx["UI"][sel] > 0)
        elig = ctx["elig"]

        # vlad deeper
        t0 = time.time()
        deeper = vlad_deeper_candidates(D, cutoff, sel, vlad_sets, max_n=max(NS))
        print(f"  vlad_deeper built in {time.time()-t0:.1f}s", flush=True)
        for N in NS:
            g, ug = gain_for_picks(deeper, tnew_sets, N)
            rows.append({
                "cutoff": cutoff, "N": N, "variant": "vlad_deeper",
                "alpha": None, "beta": None, "k": None,
                "truth_new_total": tn, "truth_new_in_vlad_total": iv,
                "gain": g, "gain_pct_of_truth_new": round(100*g/max(tn,1), 4),
                "users_with_gain": ug, "n_users": int(len(sel)),
            })

        # PPR variants
        for spec in variants_spec:
            if spec["kind"] not in ("ppr", "ppr_rare"):
                continue
            name = spec["name"]
            variant = spec["variant"]
            alpha = spec["alpha"]
            beta = spec["beta"]
            t0 = time.time()
            if spec["kind"] == "ppr_rare":
                scores = ppr_scores_rare(D, cutoff, sel, variant=variant, alpha=alpha, beta=beta, k=K)
            else:
                scores = ppr_scores(D, cutoff, sel, variant=variant, alpha=alpha, beta=beta, k=K)
            picks = topn_from_scores(scores, own, elig, vlad_sets, sel, n=max(NS))
            dt = time.time() - t0
            for N in NS:
                g, ug = gain_for_picks(picks, tnew_sets, N)
                rows.append({
                    "cutoff": cutoff, "N": N, "variant": name,
                    "alpha": alpha, "beta": beta, "k": K,
                    "truth_new_total": tn, "truth_new_in_vlad_total": iv,
                    "gain": g, "gain_pct_of_truth_new": round(100*g/max(tn,1), 4),
                    "users_with_gain": ug, "n_users": int(len(sel)),
                })
            g10 = [r for r in rows if r["cutoff"]==cutoff and r["variant"]==name and r["N"]==10][0]["gain"]
            print(f"  {name:22s} a={alpha} b={beta} gain@10={g10} ({dt:.1f}s)", flush=True)

    # summary by variant,N
    summary = []
    names = []
    for r in rows:
        if r["variant"] not in names:
            names.append(r["variant"])
    for name in names:
        for N in NS:
            rs = [r for r in rows if r["variant"] == name and r["N"] == N]
            tn = sum(r["truth_new_total"] for r in rs)
            iv = sum(r["truth_new_in_vlad_total"] for r in rs)
            g = sum(r["gain"] for r in rs)
            ug = sum(r["users_with_gain"] for r in rs)
            summary.append({
                "variant": name, "N": N,
                "alpha": rs[0]["alpha"], "beta": rs[0]["beta"], "k": rs[0]["k"],
                "n_cutoffs": len(rs),
                "truth_new_total": tn, "truth_new_in_vlad_total": iv,
                "gain_total": g,
                "gain_pct_of_truth_new": round(100*g/max(tn,1), 4),
                "users_with_gain_total": ug,
            })

    # per-cutoff diffs for each N
    diffs = []
    for N in NS:
        for cutoff in VAL_CUTOFFS:
            def get(name):
                rs = [r for r in rows if r["cutoff"]==cutoff and r["N"]==N and r["variant"]==name]
                return rs[0]["gain"] if rs else None
            q = get("qwen")
            t = get("tfidf")
            td = get("vlad_deeper")
            qf = get("qwen_a0.3_b1.0")
            tf = get("tfidf_a0.3_b1.0")
            qr1 = get("qwen_rare_b1")
            tr1 = get("tfidf_rare_b1")
            qr5 = get("qwen_rare_b5")
            tr5 = get("tfidf_rare_b5")
            diffs.append({
                "cutoff": cutoff, "N": N,
                "qwen_best": q, "tfidf_best": t, "vlad_deeper": td,
                "qwen_fixed_a0.3_b1.0": qf, "tfidf_fixed_a0.3_b1.0": tf,
                "qwen_rare_b1": qr1, "tfidf_rare_b1": tr1,
                "qwen_rare_b5": qr5, "tfidf_rare_b5": tr5,
                "qwen_minus_tfidf_best": (q - t) if q is not None and t is not None else None,
                "qwen_minus_vlad_deeper": (q - td) if q is not None and td is not None else None,
                "qwen_fixed_minus_tfidf_fixed": (qf - tf) if qf is not None and tf is not None else None,
                "qwen_rare_b1_minus_tfidf_rare_b1": (qr1 - tr1) if qr1 is not None and tr1 is not None else None,
                "qwen_rare_b1_minus_vlad_deeper": (qr1 - td) if qr1 is not None and td is not None else None,
                "qwen_rare_b5_minus_tfidf_rare_b5": (qr5 - tr5) if qr5 is not None and tr5 is not None else None,
                "qwen_rare_b5_minus_vlad_deeper": (qr5 - td) if qr5 is not None and td is not None else None,
            })

    # decision rule check
    def count_wins(a_name, b_name):
        out = {}
        for N in NS:
            wins = 0
            losses = 0
            ties = 0
            details = []
            for cutoff in VAL_CUTOFFS:
                ra = [r for r in rows if r["cutoff"]==cutoff and r["N"]==N and r["variant"]==a_name]
                rb = [r for r in rows if r["cutoff"]==cutoff and r["N"]==N and r["variant"]==b_name]
                if not ra or not rb:
                    continue
                a = ra[0]["gain"]
                b = rb[0]["gain"]
                d = a - b
                if d > 0: wins += 1
                elif d < 0: losses += 1
                else: ties += 1
                details.append({"cutoff": cutoff, "a": a, "b": b, "diff": d})
            out[str(N)] = {"wins": wins, "losses": losses, "ties": ties, "details": details}
        return out

    decision = {
        "rule": "Go to step 2 only if at equal N qwen is better than both tfidf and vlad_deeper on at least 4 out of 5 cutoffs.",
        "qwen_best_vs_tfidf_best": count_wins("qwen", "tfidf"),
        "qwen_best_vs_vlad_deeper": count_wins("qwen", "vlad_deeper"),
        "qwen_fixed_vs_tfidf_fixed": count_wins("qwen_a0.3_b1.0", "tfidf_a0.3_b1.0"),
        "qwen_rare_b1_vs_tfidf_rare_b1": count_wins("qwen_rare_b1", "tfidf_rare_b1"),
        "qwen_rare_b1_vs_vlad_deeper": count_wins("qwen_rare_b1", "vlad_deeper"),
        "qwen_rare_b5_vs_tfidf_rare_b5": count_wins("qwen_rare_b5", "tfidf_rare_b5"),
        "qwen_rare_b5_vs_vlad_deeper": count_wins("qwen_rare_b5", "vlad_deeper"),
    }
    # evaluate pass/fail per N for key comparisons
    def pass_block(a, b):
        out = {}
        for N in NS:
            w_a = decision[f"{a}_vs_{b}"][str(N)]["wins"]
            w_v = decision[f"{a}_vs_vlad_deeper"][str(N)]["wins"]
            out[str(N)] = {f"{a}_beats_{b}_on_n_cutoffs": w_a, f"{a}_beats_vlad_deeper_on_n_cutoffs": w_v,
                           "pass": (w_a >= 4 and w_v >= 4)}
        return out
    passes = {}
    for N in NS:
        w_t = decision["qwen_best_vs_tfidf_best"][str(N)]["wins"]
        w_v = decision["qwen_best_vs_vlad_deeper"][str(N)]["wins"]
        passes[str(N)] = {"qwen_beats_tfidf_on_n_cutoffs": w_t, "qwen_beats_vlad_deeper_on_n_cutoffs": w_v,
                           "pass": (w_t >= 4 and w_v >= 4)}
    decision["pass_by_N"] = passes
    decision["overall_pass_all_N"] = all(passes[str(N)]["pass"] for N in NS) if passes else False
    decision["overall_pass_any_N"] = any(passes[str(N)]["pass"] for N in NS) if passes else False

    # rare-specific pass
    rare_passes = {}
    for tag in ["b1", "b5"]:
        rp = {}
        for N in NS:
            w_t = decision[f"qwen_rare_{tag}_vs_tfidf_rare_{tag}"][str(N)]["wins"]
            w_v = decision[f"qwen_rare_{tag}_vs_vlad_deeper"][str(N)]["wins"]
            rp[str(N)] = {f"qwen_rare_{tag}_beats_tfidf_rare_{tag}_on_n_cutoffs": w_t,
                          f"qwen_rare_{tag}_beats_vlad_deeper_on_n_cutoffs": w_v,
                          "pass": (w_t >= 4 and w_v >= 4)}
        rare_passes[tag] = rp
    decision["rare_pass_by_N"] = rare_passes

    result = {
        "meta": {
            "note": "Budgeted recall: top-N NEW candidates per user (not in Vlad candidates) by PPR score; vlad_deeper = next N from Vlad generators beyond top-20, round-robin over 6 generators. " + note_extra,
            "cutoffs": VAL_CUTOFFS,
            "N_values": NS,
            "k": K,
            "variants": variants_spec,
        },
        "per_cutoff": rows,
        "summary": summary,
        "diffs_per_cutoff": diffs,
        "decision": decision,
    }
    out_path = OUT / out_name
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)

    # print compact table
    print("\n=== SUMMARY (sum over 5 cutoffs) ===")
    print("N  variant                     alpha  beta  gain   gain%   users_gain  truth_new  in_vlad")
    for s in summary:
        print(f"{s['N']:<2} {s['variant']:<27} {str(s['alpha']):<6} {str(s['beta']):<5} {s['gain_total']:<6} {s['gain_pct_of_truth_new']:<7.4f} {s['users_with_gain_total']:<11} {s['truth_new_total']:<10} {s['truth_new_in_vlad_total']}")

    print("\n=== DIFFS per cutoff ===")
    for d in diffs:
        parts = [f"N={d['N']}", d['cutoff']]
        for kname in ["qwen_best","tfidf_best","vlad_deeper","qwen_rare_b1","tfidf_rare_b1","qwen_rare_b5","tfidf_rare_b5"]:
            if d.get(kname) is not None:
                parts.append(f"{kname}={d[kname]}")
        for kname in ["qwen_minus_tfidf_best","qwen_minus_vlad_deeper","qwen_rare_b1_minus_tfidf_rare_b1","qwen_rare_b1_minus_vlad_deeper","qwen_rare_b5_minus_tfidf_rare_b5","qwen_rare_b5_minus_vlad_deeper"]:
            if d.get(kname) is not None:
                parts.append(f"{kname}={d[kname]:+d}")
        print(" ".join(parts))

    print("\n=== DECISION ===")
    for N in NS:
        p = passes[str(N)]
        print(f"N={N}: qwen>tfidf on {p['qwen_beats_tfidf_on_n_cutoffs']}/5, qwen>vlad_deeper on {p['qwen_beats_vlad_deeper_on_n_cutoffs']}/5 => {'PASS' if p['pass'] else 'FAIL'}")
    for tag in ["b1","b5"]:
        for N in NS:
            p = rare_passes[tag][str(N)]
            wt = p[f"qwen_rare_{tag}_beats_tfidf_rare_{tag}_on_n_cutoffs"]
            wv = p[f"qwen_rare_{tag}_beats_vlad_deeper_on_n_cutoffs"]
            print(f"N={N} rare_{tag}: qwen_rare>tfidf_rare on {wt}/5, qwen_rare>vlad_deeper on {wv}/5 => {'PASS' if p['pass'] else 'FAIL'}")
    print(f"Overall PASS (all N, original): {decision['overall_pass_all_N']}")
    return result


def main():
    variants_spec = []
    # selected params
    for v, p in BEST.items():
        variants_spec.append({
            "name": v,
            "variant": v,
            "alpha": p["alpha"],
            "beta": p["beta"],
            "kind": "ppr",
            "note": "best_from_step1",
        })
    # fixed same-params comparison
    for name, p in FIXED.items():
        variants_spec.append({
            "name": name,
            "variant": p["variant"],
            "alpha": p["alpha"],
            "beta": p["beta"],
            "kind": "ppr",
            "note": "fixed_a0.3_b1.0_k10",
        })
    # rarity-weighted text edges (step 1c): beta_i = beta / (1 + buy_count_i)
    for beta in [1.0, 5.0]:
        btag = int(beta)
        for variant in ["tfidf", "qwen"]:
            variants_spec.append({
                "name": f"{variant}_rare_b{btag}",
                "variant": variant,
                "alpha": 0.3,
                "beta": beta,
                "kind": "ppr_rare",
                "note": f"rarity-weighted: beta_i=beta/(1+buy_count_i), alpha=0.3 beta={beta} k=10",
            })

    run_budget(
        variants_spec,
        out_name="ppr_recall_budget_rare.json",
        note_extra="Step 1c adds rarity-weighted text edges: beta_i = beta/(1 + co-buy count of asset i before cutoff), applied symmetrically as sqrt(w_i*w_j) on text edge (i,j); co-buy edges unchanged. Same rule for qwen and tfidf. Params: alpha=0.3, beta in {1,5}, k=10, N in {2,5,10}.",
    )


if __name__ == "__main__":
    main()

"""Measure candidate recall gain from PPR over Vlad's cached candidates.

Usage:
  python ppr_recall.py --mode debug
  python ppr_recall.py --mode full

Debug: 100 fixed buyers of 2021-07-01 only (sha256 salt rule).
Full: all buyers of each dev cutoff (decision-making run).
Writes only aggregated JSON (no user/asset IDs) to members/kranina/final_ppr/outputs/.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
FINAL = _Path(__file__).resolve().parents[3] / 'final'  # Vlad's final/ (protocol, features, text)
_sys.path.append(str(FINAL))  # own folder first, then final/

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from protocol import Data, VAL_CUTOFFS, day, HORIZON
import features
from build_cache import load as load_cache, CACHE
from ppr import ppr_topn_new, _build_cobuy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SALT = "sparse-signals-ppr-v1:"
N_DEBUG = 100
DEBUG_CUTOFF = "2021-07-01"
ALPHAS = [0.3, 0.5]
BETAS = [0.5, 1.0]
K = 10
TOPN = 20


def stable_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def select_debug_users(D: Data, cutoff: str, n: int = N_DEBUG):
    """Select n buyers (users with >=1 buy in label window) by sha256(salt+customerID)."""
    c = day(cutoff)
    tx = D.tx
    fut = tx[(tx.day >= c) & (tx.day < c + HORIZON) & tx.buy]
    buyer_u = np.unique(fut.u.to_numpy())
    # keep only warm users? buyers are by definition warm-ish, but follow Vlad's buyer def
    buyer_ids = [D.users[u] for u in buyer_u]
    ranked = sorted(buyer_ids, key=lambda uid: (stable_hash(SALT + uid), uid))
    chosen = ranked[:n]
    sel = np.array([D.uidx[u] for u in chosen], dtype=np.int32)
    return sel, {
        "cutoff": cutoff,
        "salt": SALT,
        "rule": "buyers_with_purchase_in_label_window sorted by sha256(salt+customerID), take first N",
        "n_requested": n,
        "n_available_buyers": len(buyer_ids),
        "n_selected": len(chosen),
    }


def get_buyers(D: Data, cutoff: str) -> np.ndarray:
    c = day(cutoff)
    tx = D.tx
    # eligible assets logic as in features.build
    meta = D.asof(D.ai, "ISIN", c)
    A = len(D.assets)
    elig = np.zeros(A, bool)
    elig[[D.aidx[a] for a in meta.index]] = True
    elig &= D.first_price_day < c
    txe = tx[elig[tx.a.to_numpy()]]
    past = txe[txe.day < c]
    pb = past[past.buy]
    warm = np.unique(pb.u.to_numpy())
    fut = txe[(txe.day >= c) & (txe.day < c + HORIZON) & txe.buy]
    fu = np.unique(fut.u.to_numpy())
    buyers = np.intersect1d(warm, fu)
    return buyers.astype(np.int32)


def load_vlad_rows(cutoff: str, D: Data = None, users=None):
    """Load Vlad candidate rows from cache if present, else build on-the-fly.

    users=None means all buyers (same as features.build default) - used for full mode.
    users=list of user indices means only those users (debug).
    """
    cache_path = CACHE / f"rows_{cutoff}.npz"
    if cache_path.exists():
        z, info = load_cache(cutoff)
        return z, info
    # build on-the-fly (no cache write)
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
    """Return dict user_idx -> set of asset indices in Vlad's candidate rows."""
    u = z["u"]
    a = z["a"]
    # build mapping for selected users
    sel_set = set(int(x) for x in sel_users)
    out = {int(x): set() for x in sel_users}
    # filter rows belonging to selected users
    mask = np.isin(u, list(sel_set))
    uu = u[mask]
    aa = a[mask]
    for ui, ai in zip(uu.tolist(), aa.tolist()):
        out[int(ui)].add(int(ai))
    return out


def truth_new_sets(D: Data, cutoff: str, sel_users: np.ndarray):
    """Return dict user_idx -> set of NEW truth assets (bought in window, not owned before)."""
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


def eval_variant(D, cutoff, sel, vlad_sets, tnew_sets, variant, alpha, beta):
    top_idx, _ = ppr_topn_new(
        D, cutoff, sel, variant=variant, alpha=alpha, beta=beta, k=K, n=TOPN
    )
    truth_new = 0
    in_vlad = 0
    gain = 0
    new_cand_rows = 0
    per_user_gain = []
    for i, uidx in enumerate(sel.tolist()):
        tnew = tnew_sets[int(uidx)]
        vset = vlad_sets[int(uidx)]
        ppr = [int(x) for x in top_idx[i].tolist() if x >= 0]
        ppr_set = set(ppr)
        tn = len(tnew)
        iv = len(tnew & vset)
        g = len((tnew & ppr_set) - vset)
        add = len(ppr_set - vset)
        truth_new += tn
        in_vlad += iv
        gain += g
        new_cand_rows += add
        per_user_gain.append(g)
    return {
        "variant": variant,
        "alpha": alpha,
        "beta": beta if variant != "co" else None,
        "k": K,
        "topn": TOPN,
        "n_users": int(len(sel)),
        "truth_new_total": int(truth_new),
        "truth_new_in_vlad_total": int(in_vlad),
        "truth_new_in_vlad_pct": round(100.0 * in_vlad / max(truth_new, 1), 3),
        "ppr_gain_total": int(gain),
        "ppr_gain_pct_of_truth_new": round(100.0 * gain / max(truth_new, 1), 3),
        "new_candidate_rows_total": int(new_cand_rows),
        "new_candidate_rows_per_user": round(new_cand_rows / max(len(sel), 1), 3),
        "users_with_gain": int(sum(1 for x in per_user_gain if x > 0)),
    }


def run_mode(mode: str):
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    variants = [
        ("co", a, b) for a in ALPHAS for b in [0.0]  # beta irrelevant
    ] + [
        ("tfidf", a, b) for a in ALPHAS for b in BETAS
    ] + [
        ("qwen", a, b) for a in ALPHAS for b in BETAS
    ]
    # dedupe co (beta doesn't matter)
    seen = set()
    var_list = []
    for v, a, b in variants:
        key = (v, a, b if v != "co" else None)
        if key in seen:
            continue
        seen.add(key)
        var_list.append((v, a, b))

    if mode == "debug":
        cutoffs = [DEBUG_CUTOFF]
    else:
        cutoffs = list(VAL_CUTOFFS)

    all_rows = []
    sample_meta = None
    for cutoff in cutoffs:
        print(f"\n=== cutoff {cutoff} ({mode}) ===", flush=True)
        # selection
        if mode == "debug":
            sel, sample_meta = select_debug_users(D, cutoff, N_DEBUG)
        else:
            sel = get_buyers(D, cutoff)
        print(f"  selected users: {len(sel)}", flush=True)

        # Vlad candidates
        # For full mode use cached/all-buyers rows; for debug build only selected users.
        vlad_users = None if mode == "full" else sel
        z, info = load_vlad_rows(cutoff, D=D, users=vlad_users)
        vlad_sets = vlad_candidate_sets(z, sel)
        tnew_sets = truth_new_sets(D, cutoff, sel)

        # quick sanity: truth_new and in_vlad should match info totals when full
        tn = sum(len(tnew_sets[int(u)]) for u in sel)
        iv = sum(len(tnew_sets[int(u)] & vlad_sets[int(u)]) for u in sel)
        print(f"  truth_new={tn} in_vlad={iv} ({100*iv/max(tn,1):.2f}%) [vlad rows for {info.get('n_sel', '?')} users]", flush=True)
        if mode == "full":
            # sanity: our totals over all buyers should match Vlad info
            print(f"  info check: truth_new={info.get('truth_new')} truth_new_in_cand={info.get('truth_new_in_cand')} n_buyers={info.get('n_buyers')}", flush=True)

        for variant, alpha, beta in var_list:
            t0 = time.time()
            res = eval_variant(D, cutoff, sel, vlad_sets, tnew_sets, variant, alpha, beta)
            res["cutoff"] = cutoff
            res["mode"] = mode
            res["seconds"] = round(time.time() - t0, 2)
            all_rows.append(res)
            print(
                f"  {variant:5s} a={alpha} b={beta if variant!='co' else '-':>3} "
                f"gain={res['ppr_gain_total']} ({res['ppr_gain_pct_of_truth_new']:.2f}%) "
                f"new_rows={res['new_candidate_rows_total']} ({res['new_candidate_rows_per_user']:.1f}/user) "
                f"users_gain={res['users_with_gain']}  {res['seconds']}s",
                flush=True,
            )

    # aggregate per (variant,alpha,beta) across cutoffs
    summary = []
    keys = sorted(set((r["variant"], r["alpha"], r["beta"]) for r in all_rows))
    for variant, alpha, beta in keys:
        rs = [r for r in all_rows if (r["variant"], r["alpha"], r["beta"]) == (variant, alpha, beta)]
        tn = sum(r["truth_new_total"] for r in rs)
        iv = sum(r["truth_new_in_vlad_total"] for r in rs)
        gain = sum(r["ppr_gain_total"] for r in rs)
        nr = sum(r["new_candidate_rows_total"] for r in rs)
        summary.append({
            "variant": variant,
            "alpha": alpha,
            "beta": beta,
            "k": K,
            "topn": TOPN,
            "n_cutoffs": len(rs),
            "truth_new_total": tn,
            "truth_new_in_vlad_total": iv,
            "truth_new_in_vlad_pct": round(100.0 * iv / max(tn, 1), 3),
            "ppr_gain_total": gain,
            "ppr_gain_pct_of_truth_new": round(100.0 * gain / max(tn, 1), 3),
            "new_candidate_rows_total": nr,
            "new_candidate_rows_per_user": round(nr / max(sum(r["n_users"] for r in rs), 1), 3),
            "users_with_gain": sum(r["users_with_gain"] for r in rs),
        })

    # pick best by gain then fewer new rows (for full mode primary decision)
    def score_key(s):
        return (s["ppr_gain_total"], -s["new_candidate_rows_total"])

    best = max(summary, key=score_key) if summary else None
    # also report best qwen vs best tfidf
    best_by_variant = {}
    for v in ["co", "tfidf", "qwen"]:
        vs = [s for s in summary if s["variant"] == v]
        if vs:
            best_by_variant[v] = max(vs, key=score_key)

    result = {
        "mode": mode,
        "salt": SALT,
        "cutoffs": cutoffs,
        "grid": {"alphas": ALPHAS, "betas": BETAS, "k": K, "topn": TOPN},
        "per_cutoff": all_rows,
        "summary_by_variant_params": summary,
        "best_by_variant": best_by_variant,
        "best_overall": best,
        "sample_meta": sample_meta,
        "note": "Decision uses full mode (all buyers per cutoff). Debug uses 100 buyers of 2021-07-01 only.",
    }
    out_path = OUT / ("ppr_recall_debug.json" if mode == "debug" else "ppr_recall.json")
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)

    # print compact table
    print("\n=== SUMMARY (by variant+params) ===")
    print("variant  alpha  beta  gain  gain%  new_rows  rows/user  users_gain  truth_new  in_vlad%")
    for s in summary:
        print(
            f"{s['variant']:5s}  {s['alpha']:<5}  {str(s['beta']):<4}  "
            f"{s['ppr_gain_total']:<5} {s['ppr_gain_pct_of_truth_new']:<6.3f} "
            f"{s['new_candidate_rows_total']:<8} {s['new_candidate_rows_per_user']:<9.2f} "
            f"{s['users_with_gain']:<10} {s['truth_new_total']:<9} {s['truth_new_in_vlad_pct']:.3f}"
        )
    if best_by_variant:
        print("\n=== BEST BY VARIANT ===")
        for v, s in best_by_variant.items():
            print(
                f"{v}: alpha={s['alpha']} beta={s['beta']} gain={s['ppr_gain_total']} "
                f"({s['ppr_gain_pct_of_truth_new']:.3f}% of truth_new) new_rows={s['new_candidate_rows_total']}"
            )
        if "qwen" in best_by_variant and "tfidf" in best_by_variant:
            q, t = best_by_variant["qwen"], best_by_variant["tfidf"]
            print(
                f"\nLLM contribution (qwen - tfidf, best params each): "
                f"gain {q['ppr_gain_total'] - t['ppr_gain_total']:+d}, "
                f"new_rows {q['new_candidate_rows_total'] - t['new_candidate_rows_total']:+d}"
            )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["debug", "full"], required=True)
    args = ap.parse_args()
    run_mode(args.mode)


if __name__ == "__main__":
    main()

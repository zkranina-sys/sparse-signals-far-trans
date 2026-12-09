"""Personalized PageRank candidate generator for the final PPR experiment.

Builds an asset-asset transition matrix from co-buy cosine similarity (S from
features.build logic) and optional text kNN edges, then runs PPR per user.
All data is strictly before cutoff (uses features.build / text.cutoff_matrix).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
FINAL = _Path(__file__).resolve().parents[3] / 'final'  # Vlad's final/ (protocol, features, text)
_sys.path.append(str(FINAL))  # own folder first, then final/

import numpy as np

from protocol import Data, day
import text as textmod


GENS_BASE = ("g_cobuy_pop30", "g_cobuy", "g_pop30cat", "g_pop", "g_cbf", "g_pop30")


def _row_normalize(M: np.ndarray) -> np.ndarray:
    """Row-normalize a non-negative matrix; zero rows stay zero."""
    s = M.sum(axis=1, keepdims=True)
    out = np.zeros_like(M, dtype=np.float32)
    nz = s.ravel() > 0
    out[nz] = M[nz] / s[nz]
    return out


def _build_cobuy(D: Data, cutoff: str):
    """Rebuild UI, elig, S, own/warm/buy stats the same way as features.build."""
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

    # co-buy cosine similarity S (same as features.build)
    co = (UI.T @ UI).astype(float)
    dg = np.sqrt(np.diag(co)) + 1e-9
    S = co / np.outer(dg, dg)
    np.fill_diagonal(S, 0.0)
    S = S.astype(np.float32)
    S[~elig] = 0.0
    S[:, ~elig] = 0.0
    return {
        "c": c,
        "A": A,
        "meta": meta,
        "elig": elig,
        "tx": tx,
        "past": past,
        "pb": pb,
        "UI": UI,
        "S": S,
        "nU": nU,
    }


def _text_knn(D: Data, meta, elig, variant: str, k: int) -> np.ndarray:
    """Cosine-sim kNN edges for eligible assets. Returns A x A float32 matrix."""
    A = len(D.assets)
    T = np.zeros((A, A), np.float32)
    if variant == "co":
        return T
    table_name = {"tfidf": "tfidf", "qwen": "llm"}[variant]
    table = D.text_tables.get(table_name)
    if table is None:
        raise ValueError(f"text table '{table_name}' not loaded (missing emb/*.npz)")
    keys_by_asset = {D.aidx[a]: f"{a}|{ts}" for a, ts in meta["timestamp"].items()}
    E = textmod.cutoff_matrix(table, keys_by_asset, elig)  # (A, dim), unit-normalized, ineligible=0
    elig_idx = np.flatnonzero(elig)
    if len(elig_idx) == 0:
        return T
    # cosine similarities among eligible assets (E already unit-normalized)
    # compute in blocks to bound memory (833 assets total, so full matrix is tiny)
    sims = E[elig_idx] @ E[elig_idx].T  # (m, m)
    np.fill_diagonal(sims, -np.inf)
    kk = min(k, sims.shape[1] - 1)
    if kk <= 0:
        return T
    # top-k neighbors per eligible asset
    top = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
    rows = np.repeat(elig_idx, kk)
    cols = elig_idx[top.ravel()]
    vals = sims[np.arange(len(elig_idx))[:, None], top].ravel().astype(np.float32)
    # keep only positive similarities
    pos = vals > 0
    np.add.at(T, (rows[pos], cols[pos]), vals[pos])
    # symmetrize? no - instruction says "for each eligible asset - k nearest neighbors..."
    # keep directed kNN weights as specified.
    return T


def _transition(S: np.ndarray, T: np.ndarray, elig: np.ndarray, beta: float) -> np.ndarray:
    """Build row-normalized transition matrix P over assets."""
    M = S.astype(np.float32).copy()
    if beta != 0.0:
        M = M + np.float32(beta) * T.astype(np.float32)
    M[~elig] = 0.0
    M[:, ~elig] = 0.0
    np.fill_diagonal(M, 0.0)
    # row-normalize (co-buy rows already meaningful; text adds edges for sparse rows)
    P = _row_normalize(M)
    return P


def _restart_vector(D: Data, pb, sel_users: np.ndarray, c: int, A: int) -> np.ndarray:
    """R[u_idx, a] = val_share * exp(-age/90), normalized per user. sel_users are user indices."""
    n = len(sel_users)
    loc = np.full(len(D.users), -1)
    loc[sel_users] = np.arange(n)
    b = pb[loc[pb.u.to_numpy()] >= 0]
    bu = loc[b.u.to_numpy()]
    ba = b.a.to_numpy()
    bage = (c - b.day.to_numpy()).astype(np.float32)
    bval = b.value.to_numpy().astype(np.float32)
    # per-user total value
    total = np.zeros(n, np.float32)
    np.add.at(total, bu, bval)
    share = bval / np.maximum(total[bu], 1e-9)
    w = share * np.exp(-bage / 90.0).astype(np.float32)
    R = np.zeros((n, A), np.float32)
    np.add.at(R, (bu, ba), w)
    # normalize to sum 1 per user
    rs = R.sum(axis=1, keepdims=True)
    nz = rs.ravel() > 0
    R[nz] = R[nz] / rs[nz]
    return R


def ppr_scores(
    D: Data,
    cutoff: str,
    sel: np.ndarray,
    variant: str,
    alpha: float = 0.5,
    beta: float = 1.0,
    k: int = 10,
    n_iter: int = 30,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute PPR scores for selected users.

    Args:
        D: loaded Data object.
        cutoff: ISO date string.
        sel: array of user indices (into D.users) to score.
        variant: one of 'co', 'tfidf', 'qwen'.
        alpha: restart probability.
        beta: weight for text edges.
        k: number of text neighbors.
        n_iter: power iterations.
        batch_size: users per batch.

    Returns:
        scores: (len(sel), n_assets) float32 PPR scores. Own/ineligible assets are
        NOT masked here (caller should mask).
    """
    if variant not in ("co", "tfidf", "qwen"):
        raise ValueError(f"unknown variant: {variant}")
    ctx = _build_cobuy(D, cutoff)
    A = ctx["A"]
    elig = ctx["elig"]
    S = ctx["S"]
    T = _text_knn(D, ctx["meta"], elig, variant=variant, k=k)
    P = _transition(S, T, elig=elig, beta=(0.0 if variant == "co" else beta))
    R = _restart_vector(D, ctx["pb"], np.asarray(sel), ctx["c"], A)

    scores = np.zeros((len(sel), A), np.float32)
    for i0 in range(0, len(sel), batch_size):
        X = R[i0:i0 + batch_size].copy()
        Rb = R[i0:i0 + batch_size]
        for _ in range(n_iter):
            X = alpha * Rb + (1.0 - alpha) * (X @ P)
        scores[i0:i0 + batch_size] = X
    # zero out ineligible (should already be zero, but be safe)
    scores[:, ~elig] = 0.0
    return scores


def ppr_topn_new(
    D: Data,
    cutoff: str,
    sel: np.ndarray,
    variant: str,
    alpha: float,
    beta: float,
    k: int = 10,
    n: int = 20,
    n_iter: int = 30,
    batch_size: int = 256,
):
    """Return top-n new (not owned before cutoff, eligible) assets per user.

    Returns (top_idx, scores) where top_idx is (len(sel), n) int32 with -1 padding.
    """
    ctx = _build_cobuy(D, cutoff)
    A = ctx["A"]
    elig = ctx["elig"]
    # own mask for selected users
    UI = ctx["UI"]
    own = UI[np.asarray(sel)] > 0
    blocked = own | (~elig[None, :])

    S = ctx["S"]
    T = _text_knn(D, ctx["meta"], elig, variant=variant, k=k)
    P = _transition(S, T, elig=elig, beta=(0.0 if variant == "co" else beta))
    R = _restart_vector(D, ctx["pb"], np.asarray(sel), ctx["c"], A)

    top_idx = np.full((len(sel), n), -1, np.int32)
    top_scores = np.zeros((len(sel), n), np.float32)
    for i0 in range(0, len(sel), batch_size):
        X = R[i0:i0 + batch_size].copy()
        Rb = R[i0:i0 + batch_size]
        bl = blocked[i0:i0 + batch_size]
        for _ in range(n_iter):
            X = alpha * Rb + (1.0 - alpha) * (X @ P)
        X[bl] = -np.inf
        # top-n per row
        kk = min(n, X.shape[1])
        part = np.argpartition(-X, kth=kk - 1, axis=1)[:, :kk]
        # sort the top-k
        row = np.arange(X.shape[0])[:, None]
        part_scores = X[row, part]
        ord_ = np.argsort(-part_scores, axis=1)
        part = part[row, ord_]
        part_scores = part_scores[row, ord_]
        # filter -inf (no candidates)
        valid = np.isfinite(part_scores)
        out_idx = np.full((X.shape[0], n), -1, np.int32)
        out_sc = np.zeros((X.shape[0], n), np.float32)
        # fill left-to-right
        for i in range(X.shape[0]):
            v = np.flatnonzero(valid[i])
            m = min(len(v), n)
            out_idx[i, :m] = part[i, v[:m]].astype(np.int32)
            out_sc[i, :m] = part_scores[i, v[:m]].astype(np.float32)
        top_idx[i0:i0 + batch_size] = out_idx
        top_scores[i0:i0 + batch_size] = out_sc
    return top_idx, top_scores

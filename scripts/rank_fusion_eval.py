"""Rank-based vs score-based fusion on saved windows (user question 2026-11-27: "can our logic be
more rank based? not just add scores"). Input: a diag window parquet with the per-model columns
sim1 (first model), sim2 (second model), phys (Learned Physics) and fw (formula-word), the last two
NaN outside the rescored top. The first stage (z-sum of sim1, sim2) picks the top --top rows, as in
the pipeline; fusion variants reorder those rows only, the rest keep the first-stage order.

Variants:
  zsum        the pipeline's order (column ``sim``, which already holds the z-sum)
  rrf k       sum over the 4 models of 1 / (k + rank within the top)
  borda       mean rank (lower better)
  median      median rank
  consensus   z-sum order, but a candidate ranked 1st by >= 2 of the 4 models goes to rank 1
Metrics: window MRR@25 and top-1 rate (0-1, higher better), per split, paired diff vs zsum with a
95 % bootstrap interval. Library slots are not modelled.

    python scripts/rank_fusion_eval.py artifacts/cmp/rankfuse_026r.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

MODELS = ("sim1", "sim2", "phys", "fw")


def zs(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def rank_of(score: np.ndarray) -> np.ndarray:
    """1-based rank, best first (stable)."""
    r = np.empty(len(score), int)
    r[np.argsort(-score, kind="stable")] = np.arange(1, len(score) + 1)
    return r


def variants(g: pd.DataFrame, top_n: int) -> dict[str, np.ndarray]:
    """Scores (higher better) for every variant over the whole window."""
    n = len(g)
    first = zs(g.sim1.to_numpy(float)) + zs(g.sim2.to_numpy(float))
    top = np.argsort(-first, kind="stable")[: min(top_n, n)]
    base = -rank_of(first).astype(float)  # rows outside the top keep this order, below the top

    def put(top_score: np.ndarray) -> np.ndarray:
        sc = base - 1e6  # outside the top: below every top row
        sc[top] = 1e6 + top_score
        return sc

    rk = []
    for m in MODELS:
        v = g[m].to_numpy(float)[top]
        v = np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0.0)
        rk.append(rank_of(v))
    rk = np.array(rk)  # models x top
    out = {"zsum": g.sim.to_numpy(float)}
    for k in (5, 20, 60):
        out[f"rrf {k}"] = put((1.0 / (k + rk)).sum(0))
    out["borda"] = put(-rk.mean(0))
    out["median"] = put(-np.median(rk, 0) - 1e-3 * rk.mean(0))
    z = out["zsum"].copy()
    firsts, counts = np.unique(top[np.argmin(rk, axis=1)], return_counts=True)
    if counts.max() >= 2:
        z[firsts[np.argmax(counts)]] = z.max() + 1.0
    out["consensus"] = z
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--top", type=int, default=64)
    a = ap.parse_args()
    w = pd.read_parquet(a.path)
    recs = []
    for (sp, q), g in w.groupby(["split", "qid"], sort=False):
        g = g.drop_duplicates("ik14").reset_index(drop=True)
        ans = g.is_answer.to_numpy(bool)
        if not ans.any():
            continue
        for name, sc in variants(g, a.top).items():
            r = rank_of(sc)[ans].min()
            recs.append({"split": sp, "qid": q, "variant": name,
                         "mrr": 1.0 / r if r <= 25 else 0.0, "top1": float(r == 1)})  # fmt: skip
    r = pd.DataFrame(recs)
    rng = np.random.default_rng(0)
    print("window MRR@25 / top-1 rate (0-1, higher better); [paired diff vs zsum, 95 % CI]")
    for sp, gs in r.groupby("split"):
        b = gs[gs.variant == "zsum"].set_index("qid")
        print(f"\n{sp} ({len(b)} queries with the answer in the window)")
        for name, gv in gs.groupby("variant", sort=False):
            v = gv.set_index("qid").loc[b.index]
            cells = []
            for col in ("mrr", "top1"):
                d = (v[col] - b[col]).to_numpy()
                bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]
                cells.append(f"{v[col].mean():.3f} [{d.mean():+.3f}; {np.percentile(bs, 2.5):+.3f}"
                             f"..{np.percentile(bs, 97.5):+.3f}]")  # fmt: skip
            print(f"  {name:10s} mrr {cells[0]}   top1 {cells[1]}")


if __name__ == "__main__":
    main()

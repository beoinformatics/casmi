"""Baseline heuristic combiner on saved windows (user, 2026-11-27): the z-sum order, overridden when
the z-sum is unsure and a single model is clearly confident.

Margin of a model in a query = (its top score - its second score) / std of its scores over the rows
it scored. Rules, applied per query on top of the z-sum (column ``sim``):
  override@1   z-sum margin < its median and some model m in {Dcut, Dphys, Learned Physics} has
               margin > its own 2/3 quantile and a different top pick -> m's pick goes to rank 1
               (the most confident such model, margin relative to its threshold)
  override@2   the same, but the pick goes to rank 2 (the z-sum's top stays first)
  majority@1   >= 2 of the 3 models share a top pick that differs from the z-sum's -> rank 1
Thresholds (medians, quantiles) are fitted on the other split (np <-> nplib), never on the scored
one. Metrics: window top-1 rate and MRR@25 (0-1, higher better), per split, paired diff vs z-sum
with a 95 % bootstrap interval; plus how often each rule fired and whether the move was right.

    python scripts/heuristic_combiner.py artifacts/cmp/rankfuse_026r.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

MODELS = {"sim1": "Dcut", "sim2": "Dphys", "phys": "Learned Physics"}


def margin_top(v: np.ndarray) -> tuple[float, int]:
    ok = np.flatnonzero(np.isfinite(v))
    if len(ok) < 2:
        return np.nan, -1
    x = v[ok]
    o = np.argsort(-x, kind="stable")
    s = x.std()
    return (x[o[0]] - x[o[1]]) / (s if s > 0 else 1.0), int(ok[o[0]])


def per_query(w: pd.DataFrame) -> list[dict]:
    out = []
    for (sp, q), g in w.groupby(["split", "qid"], sort=False):
        g = g.drop_duplicates("ik14").reset_index(drop=True)
        if not g.is_answer.any() or len(g) < 2:
            continue
        r = {"split": sp, "qid": q, "z": g.sim.to_numpy(float), "ans": g.is_answer.to_numpy(bool)}
        r["mz"], r["tz"] = margin_top(r["z"])
        for m in MODELS:
            r[f"m_{m}"], r[f"t_{m}"] = margin_top(g[m].to_numpy(float))
        out.append(r)
    return out


def rank_answer(order: np.ndarray, ans: np.ndarray) -> int:
    pos = np.flatnonzero(ans[order])
    return int(pos[0]) + 1 if len(pos) else 10**6


def apply(r: dict, rule: str, thr: dict) -> np.ndarray:
    order = np.argsort(-r["z"], kind="stable")
    pick, slot = -1, 1
    if rule.startswith("override") and r["mz"] < thr["z"]:
        best = 0.0
        for m in MODELS:
            mm, t = r[f"m_{m}"], r[f"t_{m}"]
            if np.isfinite(mm) and mm > thr[m] and t != r["tz"] and mm / thr[m] > best:
                best, pick = mm / thr[m], t
        slot = 2 if rule.endswith("2") else 1
    elif rule == "majority@1":
        tops = [r[f"t_{m}"] for m in MODELS if r[f"t_{m}"] >= 0]
        vals, cnt = np.unique(tops, return_counts=True) if tops else ([], [])
        if len(cnt) and cnt.max() >= 2 and vals[np.argmax(cnt)] != r["tz"]:
            pick = int(vals[np.argmax(cnt)])
    if pick < 0:
        return order
    rest = order[order != pick]
    return np.concatenate([rest[: slot - 1], [pick], rest[slot - 1 :]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--q", type=float, default=2 / 3, help="model-margin quantile for 'confident'")
    a = ap.parse_args()
    qs = per_query(pd.read_parquet(a.path))
    splits = sorted({r["split"] for r in qs})
    rng = np.random.default_rng(0)
    print("window top-1 / MRR@25 (0-1, higher better); [paired diff vs z-sum, 95 % CI]; "
          "fired = queries changed, right/wrong = answer moved to / off rank 1")  # fmt: skip
    for sp in splits:
        fit = [r for r in qs if r["split"] != sp] or [r for r in qs if r["split"] == sp]
        thr = {"z": np.nanmedian([r["mz"] for r in fit])}
        for m in MODELS:
            thr[m] = np.nanquantile([r[f"m_{m}"] for r in fit], a.q)
        test = [r for r in qs if r["split"] == sp]
        src = "other split" if any(r["split"] != sp for r in qs) else "same split (only one)"
        print(f"\n{sp}: {len(test)} queries with the answer in the window; thresholds from {src}")
        base = np.array([rank_answer(np.argsort(-r["z"], kind="stable"), r["ans"]) for r in test])
        for rule in ("z-sum", "override@1", "override@2", "majority@1"):
            rk = base if rule == "z-sum" else np.array(
                [rank_answer(apply(r, rule, thr), r["ans"]) for r in test])  # fmt: skip
            cells = []
            for f in (lambda x: (x == 1).astype(float), lambda x: np.where(x <= 25, 1 / x, 0.0)):
                d = f(rk) - f(base)
                bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]
                cells.append(f"{f(rk).mean():.3f} [{d.mean():+.3f}; {np.percentile(bs, 2.5):+.3f}"
                             f"..{np.percentile(bs, 97.5):+.3f}]")  # fmt: skip
            fired = int((rk != base).sum())
            right = int(((rk == 1) & (base != 1)).sum())
            wrong = int(((rk != 1) & (base == 1)).sum())
            print(f"  {rule:11s} top1 {cells[0]}   mrr {cells[1]}   fired {fired:3d} "
                  f"(+{right} / -{wrong} at rank 1)")  # fmt: skip


if __name__ == "__main__":
    main()

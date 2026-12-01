"""Interleave a model-only list with a library list (user idea, 2026-11-28).

A = today's window ranking (026r final score, library unused below the hit threshold).
B = structures ordered by library score L (mean over query spectra of the best same-mode cosine),
    including library structures outside the candidate window. Hits >= 0.7 keep their slots first
    (as today), so only queries without a hit change.
Layouts (deduplicated by IK14):
  interleave   A1 B1 A2 B2 ... (or B1 A1 B2 A2 ... when B wins #1)
  B1 at 2      A1 B1 A2 A3 ...  (B1 A1 A2 ... when B wins #1)
  B1,B2 at 2,4 A1 B1 A2 B2 A3 A4 ...
Who gets #1: B when its top L >= t (t = 1.0: never).
Conditions c1 / c2-sim (answer's library scores removed: the answer is not in B). Mix p x c1 +
(1 - p) x c2-sim at p = 0.29 (share of window candidates with references) and 0.15 (LB, probe A).

Metric: answer's final rank, MRR@25 (higher better).

    python scripts/interleave_eval.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from unified_lib_eval import lib_scores  # noqa: E402

HIT = 0.7
T_FIRST = (1.0, 0.6, 0.5, 0.4)


def merged(a: list, b: list, layout: str, b_first: bool) -> list:
    if layout == "interleave":
        x, y = (b, a) if b_first else (a, b)
        out = [v for pair in zip(x, y, strict=False) for v in pair]
        n = min(len(x), len(y))
        out += x[n:] + y[n:]
    else:
        k = 1 if layout == "B1 at 2" else 2
        ins, rest = b[:k], a
        if b_first:
            out = [ins[0]] + rest[:1] + ins[1:2] + rest[1:] if k == 2 else ins + rest
        else:
            out = rest[:1] + ins[:1] + rest[1:2] + ins[1:2] + rest[2:] if k == 2 else \
                rest[:1] + ins + rest[1:]  # fmt: skip
    seen, res = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            res.append(v)
    return res


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))]
    L = lib_scores()
    ans_of = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    rows = []
    for cond in ("c1", "c2-sim"):
        for q, g in w.groupby("qid"):
            ans = ans_of[q]
            lq = L[L.qid == q].sort_values("L", ascending=False, kind="stable")
            if cond == "c2-sim":
                lq = lq[~lq.ik14.isin(ans)]
            hits = lq[lq.L >= HIT].ik14.tolist()
            b = lq[lq.L < HIT].ik14.tolist()
            a = [k for k in g.sort_values("final", ascending=False, kind="stable").ik14
                 if k not in set(hits)]  # fmt: skip
            top_l = float(lq[lq.L < HIT].L.iloc[0]) if len(b) else np.nan
            grp = "hit" if hits else ("refs < 0.7" if len(b) else "no refs")
            variants = [("today", "none", 1.0)]
            variants += [(f"{lay} | B #1 if L >= {t}", lay, t)
                         for lay in ("interleave", "B1 at 2", "B1,B2 at 2,4") for t in T_FIRST]  # fmt: skip  # noqa: E501
            for name, lay, t in variants:
                if lay == "none" or hits or not b:
                    lst = hits + a
                else:
                    lst = hits + merged(a, b, lay, top_l >= t)
                rk = next((i + 1 for i, k in enumerate(lst[:25]) if k in ans), 0)
                rows.append({"cond": cond, "split": g.split.iloc[0], "grp": grp, "v": name,
                             "mrr": 1 / rk if rk else 0.0})  # fmt: skip
    r = pd.DataFrame(rows)
    t = r.pivot_table(index="v", columns=["cond", "split"], values="mrr", aggfunc="mean",
                      sort=False)  # fmt: skip
    for name, p in (("mix 0.29", 0.29), ("mix 0.15", 0.15)):
        for sp in ("np_holdout", "nplib_holdout"):
            t[(name, sp)] = p * t[("c1", sp)] + (1 - p) * t[("c2-sim", sp)]
    print(f"{w.qid.nunique()} queries; answer's final rank, MRR@25 (higher better)")
    print(t.round(3).to_string())
    print(r[r.v == "today"].groupby(["cond", "grp"]).size().to_string())


if __name__ == "__main__":
    main()

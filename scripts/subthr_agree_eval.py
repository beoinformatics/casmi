"""Sub-threshold library leader, gated by agreement with the model (8 Dec, user: "we DO get
correct spectral matches, half the time top ranking, but often below our 0.7 cutoff").

Data and conditions as scripts/hits_analog_eval.py (026r windows top 64, 550 c1 queries, query
copies removed; c1 = pairs as cached, c2 = answer's pairs removed, c2-far = pairs of every
structure with Tanimoto >= 0.7 to the answer removed). Base = R0 (026r: hits >= 0.7 first).
Only queries without a hit are touched. Sub-threshold leader = window structure with the highest
library score L in [floor, 0.7). Rules:
  S2 f          leader at slot 2 (7 Dec replay)
  A1 k f        leader at slot 1 if the model ranks it <= k, else unchanged
  A12 k f       leader at slot 1 if model rank <= k, else slot 2
  AM k f m      A1 plus margin: L(leader) - L(second structure) >= m
  AN k f n      A1 plus >= n references for the leader
Metric: MRR@25 (higher better), holdouts (np_holdout + nplib_holdout); mixes s*c1 + (1-s)*c2-far
and s*c1 + (1-s)*c2 (harsher: relatives keep their spectra).

    python scripts/subthr_agree_eval.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from hits_analog_eval import load, order_with_hits, rr_of  # noqa: E402


def apply_rule(base, score, L, nref, rule):
    kind, k, floor, extra = rule
    hit = np.isfinite(L) & (L >= 0.7)
    if hit.any():
        return base
    Lf = np.where(np.isfinite(L), L, -1.0)
    li = int(np.argmax(Lf))
    if Lf[li] < floor:
        return base
    by = list(np.argsort(-score, kind="stable"))
    mrank = by.index(li) + 1
    if kind == "AM":
        second = np.sort(Lf)[-2] if len(Lf) > 1 else -1.0
        if Lf[li] - max(second, 0.0) < extra:
            return base
    if kind == "AN" and nref[li] < extra:
        return base
    rest = [i for i in base if i != li]
    if kind == "S2":
        return rest[:1] + [li] + rest[1:]
    if mrank <= k:
        return [li] + rest
    if kind == "A12":
        return rest[:1] + [li] + rest[1:]
    return base


def main() -> None:
    d = load()
    rules = [("S2", 0, f, 0) for f in (0.4, 0.5)]
    for k in (1, 2, 3, 5, 10):
        for f in (0.3, 0.4, 0.5, 0.6):
            rules.append(("A1", k, f, 0))
    rules += [("A12", k, f, 0) for k in (3, 5) for f in (0.4, 0.5)]
    rules += [("AM", k, f, m) for k in (3, 5) for f in (0.3, 0.4) for m in (0.05, 0.1, 0.2)]
    rules += [("AN", k, f, n) for k in (3, 5) for f in (0.3, 0.4) for n in (3, 10)]
    rows = []
    for (q, cond), g in d.groupby(["qid", "cond"], sort=False):
        sc, L, nr, ans = (g.final.to_numpy(float), g.L.to_numpy(float), g.nref.to_numpy(float),
                          g.is_answer.to_numpy())  # fmt: skip
        base = order_with_hits(sc, L, nr, "R0")
        r = {"qid": q, "cond": cond, "split": g.split.iloc[0], "R0": rr_of(base, ans)}
        for rule in rules:
            o = apply_rule(base, sc, L, nr, rule)
            r[" ".join(map(str, rule))] = rr_of(o, ans)
            r["fired " + " ".join(map(str, rule))] = o is not base
        rows.append(r)
    A = pd.DataFrame(rows)
    names = ["R0"] + [" ".join(map(str, r)) for r in rules]
    for split_set, label in ((["np_tune"], "np_tune (tuning)"),
                             (["np_holdout", "nplib_holdout"], "holdouts")):  # fmt: skip
        h = A[A.split.isin(split_set)]
        t = h.groupby("cond")[names].mean().T
        fired = h.groupby("cond")[[f"fired {n}" for n in names[1:]]].mean().T
        fired.index = names[1:]
        for s in (0.15, 0.4):
            t[f"mix{int(s * 100)} far"] = s * t["c1"] + (1 - s) * t["c2-far"]
            t[f"mix{int(s * 100)} c2"] = s * t["c1"] + (1 - s) * t["c2"]
        base = t.loc["R0"]
        dt = (t - base).add_prefix("d ")
        out = pd.concat([t[["c1", "c2", "c2-far"]], dt[[c for c in dt if "mix" in c]],
                         fired.add_prefix("fired ")], axis=1)  # fmt: skip
        print(f"\n== {label}, n queries {h.qid.nunique()}; MRR@25 (higher better), d = vs R0; "
              "fired = share of queries changed")
        print(out.round(3).to_string())
    A.to_parquet("build/subthr_agree_eval.parquet")


if __name__ == "__main__":
    main()

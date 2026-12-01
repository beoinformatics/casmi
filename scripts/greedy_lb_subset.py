"""Greedy query elimination towards the LB (user idea, 2026-11-28).

Cells: every validation query of the cached 026r c1 windows twice, as c1 (answer's references kept;
caution: nplib c1 is inflated by library copies of the query spectra) and as c2-sim (answer's
library scores removed). Per cell: 026r's final reciprocal rank (unified_lib_eval.final_rank,
reproduces 026r for 96 % of queries) and its LB stratum, as the probes define them:
  neg     any negative-mode spectrum                         (026z1: LB 0.224)
  weak    positive only, best library cosine < 0.825         (026y:  LB 0.127)
  poshit  positive only, best library cosine >= 0.825        (026z2: LB 0.016)
Equations: stratum contribution = sum of rr over the kept cells of that stratum / number of kept
cells (the probes blank the other molecules), = the probe's LB score; total 0.368. Greedy: remove
the cell whose removal lowers sum ((contribution - LB) / sigma)^2 most; sigma 0.035 (LB SE).
Stop when the error is below the number of equations (within noise) or nothing improves.

Reports the kept composition: c1 share, np / nplib, strata shares, mean rr per stratum.

    python scripts/greedy_lb_subset.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from unified_lib_eval import final_rank, lib_scores  # noqa: E402

LB = {"neg": 0.224, "weak": 0.127, "poshit": 0.016}
SIGMA = 0.035


def cells() -> pd.DataFrame:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))].merge(lib_scores(), on=["qid", "ik14"], how="left")
    out = []
    for q, g in w.groupby("qid"):
        modes = json.loads(g.spec_meta.iloc[0])["modes"]
        neg = "negative" in modes
        ans = g.is_answer.to_numpy()
        for cond in ("c1", "c2"):
            L = g.L.to_numpy(float).copy()
            if cond == "c2":
                L[ans] = np.nan
            best = np.nanmax(L) if np.isfinite(L).any() else 0.0
            rk = final_rank(g.ik14.to_numpy(), g.final.to_numpy(float), L, ans)
            st = "neg" if neg else ("poshit" if best >= 0.825 else "weak")
            out.append({"qid": q, "split": g.split.iloc[0], "cond": cond, "stratum": st,
                        "rr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
    return pd.DataFrame(out)


def error(rr_sum: dict, n: int) -> float:
    return sum(((rr_sum[s] / n - v) / SIGMA) ** 2 for s, v in LB.items())


def describe(d: pd.DataFrame, tag: str) -> None:
    n = len(d)
    parts = [f"{tag}: {n} cells", f"c1 share {(d.cond == 'c1').mean():.2f}",
             f"nplib share {(d.split == 'nplib_holdout').mean():.2f}"]  # fmt: skip
    for s in LB:
        g = d[d.stratum == s]
        parts.append(f"{s}: share {len(g) / n:.2f}, MRR {g.rr.mean() if len(g) else 0:.3f}, "
                     f"contribution {g.rr.sum() / n:.3f} (LB {LB[s]})")  # fmt: skip
    print("\n  ".join(parts))


def main() -> None:
    d = cells()
    describe(d, "all cells")
    keep = np.ones(len(d), bool)
    st, rr = d.stratum.to_numpy(), d.rr.to_numpy()
    sums = {s: rr[st == s].sum() for s in LB}
    n = len(d)
    err = error(sums, n)
    path = [(n, err)]
    while err > len(LB) and n > 20:
        best_i, best_e = -1, err
        for i in np.flatnonzero(keep):
            s2 = dict(sums)
            s2[st[i]] -= rr[i]
            e = error(s2, n - 1)
            if e < best_e:
                best_i, best_e = i, e
        if best_i < 0:
            break
        keep[best_i] = False
        sums[st[best_i]] -= rr[best_i]
        n -= 1
        err = best_e
        path.append((n, err))
    print(f"\nerror (sum of squared z) {path[0][1]:.1f} -> {err:.1f} after removing "
          f"{len(d) - n} of {len(d)} cells")  # fmt: skip
    describe(d[keep], "kept")
    rem = d[~keep]
    print("\nremoved cells by condition x stratum x split:")
    print(rem.groupby(["cond", "stratum", "split"]).size().to_string())
    d.assign(kept=keep).to_csv("build/greedy_lb_subset.csv", index=False)


if __name__ == "__main__":
    main()

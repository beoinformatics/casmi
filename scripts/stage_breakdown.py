"""Where does the pipeline lose the score? Per validation query, the MRR@25 loss (1 - reciprocal
rank) is split over the stages of the ranking:

- pool:    truth not in the candidate window (train ∪ COCONUT, ±10 ppm) -> loss 1;
- library: library hits of other structures fill slots ahead of the window;
- formula: candidates of other formulas rank above the truth;
- within:  isomers of the truth's own formula rank above it (the gate's job).

Counterfactuals: rr_nolib = 1/window rank, rr_wf = 1/within-formula rank (truth's formula first);
loss_library = rr_nolib - rr, loss_formula = rr_wf - rr_nolib, loss_within = 1 - rr_wf; the four
add up to 1 - rr. Reads the scored windows of scripts/evaluate.py cfg "diag_windows" and works on
the interim files (<path>.partial.parquet, written every 25 queries) while the run is going.

    python scripts/stage_breakdown.py build/stage_026c_*.parquet
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd


def per_query(d: pd.DataFrame, k: int = 25) -> dict:
    s = d.final.to_numpy(float)
    ans = d.is_answer.to_numpy(bool)
    rec = {"n_window": len(d), "n_lib": int(d.n_lib_slots.iloc[0]), "in_pool": bool(ans.any())}
    if not ans.any():
        return rec | {"rr": 0.0, "rr_nolib": 0.0, "rr_wf": 0.0, "formula_rank": np.nan,
                      "within_rank": np.nan, "n_formulas": d.formula.nunique()}  # fmt: skip
    i = int(np.flatnonzero(ans)[np.argmax(s[ans])])
    t, f = s[i], d.formula.iloc[i]
    other = ~ans
    win_rank = 1 + int((s[other] > t).sum())
    same = (d.formula.to_numpy() == f) & other
    within = 1 + int((s[same] > t).sum())
    fbest = d.assign(s=s).groupby("formula").s.max()
    fbest[f] = max(fbest[f], t)
    frank = 1 + int((fbest.drop(f) > fbest[f]).sum())

    def rr(r):
        return 1.0 / r if r <= k else 0.0

    return rec | {
        "rr": rr(rec["n_lib"] + win_rank),
        "rr_nolib": rr(win_rank),
        "rr_wf": rr(within),
        "formula_rank": frank,
        "within_rank": within,
        "n_formulas": len(fbest),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="diag window parquets (globs; .partial ok)")
    ap.add_argument("--out", default="build/stage_breakdown.parquet")
    a = ap.parse_args()
    files = sorted({p for g in a.paths for p in glob.glob(g)})
    # a finished run's file supersedes its .partial twin
    final = {p for p in files if not p.endswith(".partial.parquet")}
    files = [p for p in files if not (p.endswith(".partial.parquet")
             and p.replace(".partial.parquet", ".parquet") in final)]  # fmt: skip
    w = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    if "final" not in w:
        raise SystemExit("no 'final' column: run evaluate.py with the current learned.py")
    rows = [
        {"qid": q, "split": sp, "cond": c} | per_query(d)
        for (q, sp, c), d in w.groupby(["qid", "split", "cond"], sort=False)
    ]
    r = pd.DataFrame(rows)
    r["loss_pool"] = (~r.in_pool).astype(float)
    r["loss_library"] = np.where(r.in_pool, r.rr_nolib - r.rr, 0)
    r["loss_formula"] = np.where(r.in_pool, r.rr_wf - r.rr_nolib, 0)
    r["loss_within"] = np.where(r.in_pool, 1 - r.rr_wf, 0)
    print(f"files: {', '.join(Path(p).name for p in files)}")
    print("MRR@25 (higher better) and its loss by stage (share of 1.0 per query, lower better):")
    t = r.groupby(["split", "cond"]).agg(
        queries=("rr", "size"),
        mrr=("rr", "mean"),
        loss_pool=("loss_pool", "mean"),
        loss_library=("loss_library", "mean"),
        loss_formula=("loss_formula", "mean"),
        loss_within=("loss_within", "mean"),
    )
    pd.set_option("display.width", 200)
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    p = r[r.in_pool]
    print("\nTruth in pool: rank of its formula and its rank among its isomers (share of queries):")
    s = p.groupby(["split", "cond"]).agg(
        queries=("rr", "size"),
        formula_top1=("formula_rank", lambda v: (v == 1).mean()),
        formula_top3=("formula_rank", lambda v: (v <= 3).mean()),
        within_top1=("within_rank", lambda v: (v == 1).mean()),
        within_top5=("within_rank", lambda v: (v <= 5).mean()),
        median_formulas=("n_formulas", "median"),
        median_window=("n_window", "median"),
        lib_slots=("n_lib", "mean"),
    )
    print(s.to_string(float_format=lambda v: f"{v:.3f}"))
    r.to_parquet(a.out, index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

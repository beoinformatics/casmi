"""Model ensemble on the within-formula gate: do two models' scores combine?

For each query, the candidates with the answer's formula are scored by each model (diag-window
parquets from evaluate.py ``diag_windows``); scores are z-normalised within the query and summed
with weight w for the second model. No tuning on the holdout: w is reported on a fixed grid, and
w = 1 (equal weights) is the pre-registered choice. Also reports how often each model ranks the
answer first where the other does not (complementarity), and a per-polarity split if the
query spectra polarities are known.

    python scripts/combine_gate.py artifacts/cmp/mergedz_emb.parquet artifacts/cmp/dreams_emb.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def same_formula(path: str) -> pd.DataFrame:
    w = pd.read_parquet(path, columns=["qid", "split", "ik14", "formula", "sim", "is_answer"])
    af = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(af)]
    return w.drop_duplicates(["qid", "ik14"])


def z(x: pd.Series) -> pd.Series:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else x * 0.0


def rr(g: pd.DataFrame, col: str) -> float:
    s = g[col].to_numpy()
    a = g.is_answer.to_numpy()
    return 1.0 / (1 + int((s > s[a].max()).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--weights", nargs="*", type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--polarity", default="", help="parquet qid -> polarity class (optional)")
    args = ap.parse_args()
    a, b = same_formula(args.a), same_formula(args.b)
    d = a.merge(b[["qid", "ik14", "sim"]], on=["qid", "ik14"], suffixes=("_a", "_b"))
    d["za"] = d.groupby("qid").sim_a.transform(z)
    d["zb"] = d.groupby("qid").sim_b.transform(z)
    cols = ["sim_a", "sim_b"]
    for w in args.weights:
        d[f"a+{w}b"] = d.za + w * d.zb
        cols.append(f"a+{w}b")
    res = []
    for (sp, q), g in d.groupby(["split", "qid"]):
        if g.is_answer.any():
            res.append({"split": sp, "qid": q, **{c: rr(g, c) for c in cols}})
    r = pd.DataFrame(res)
    if args.polarity:
        pol = pd.read_parquet(args.polarity).set_index("qid").polarity
        r["polarity"] = r.qid.map(pol).fillna("?")
    print(f"A = {args.a}\nB = {args.b}\nwithin-formula MRR (n queries):")
    print(r.groupby("split")[cols].mean().round(3).assign(n=r.groupby("split").size()))
    if args.polarity:
        print(r.groupby(["split", "polarity"])[cols].mean().round(3))
    for sp, g in r.groupby("split"):
        a1, b1 = g.sim_a == 1, g.sim_b == 1
        print(
            f"{sp}: answer ranked 1st by A only {(a1 & ~b1).mean():.2f}, B only "
            f"{(b1 & ~a1).mean():.2f}, both {(a1 & b1).mean():.2f}; "
            f"rank correlation of A, B reciprocal ranks {g.sim_a.corr(g.sim_b, 'spearman'):.2f}"
        )
        x = (g["a+1.0b"] - g.sim_a).to_numpy() if "a+1.0b" in g else None
        if x is not None:
            rng = np.random.default_rng(0)
            bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
            print(
                f"   equal-weight ensemble vs A: {x.mean():+.3f} "
                f"(95 % CI {np.percentile(bs, 2.5):+.3f} .. {np.percentile(bs, 97.5):+.3f})"
            )


if __name__ == "__main__":
    main()

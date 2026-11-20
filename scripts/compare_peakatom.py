"""Within-formula gate comparison of peak-fragment runs (diag parquets
artifacts/cmp/peakatom_<name>.parquet) against the first name: peak-fragment alone (sim_pf)
and combined (sim), CHO / N split, paired bootstrap CIs, and the equal-weight z-score
ensemble of the last two runs.

    python scripts/compare_peakatom.py v2 C D
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def load(name: str) -> pd.DataFrame:
    w = pd.read_parquet(
        f"artifacts/cmp/peakatom_{name}.parquet",
        columns=["qid", "split", "ik14", "formula", "sim", "sim_pf", "is_answer"],
    )
    af = w[w.is_answer].groupby("qid").formula.first()
    return w[w.formula == w.qid.map(af)].drop_duplicates(["qid", "ik14"])


def rr(s: np.ndarray, a: np.ndarray) -> float:
    s = np.nan_to_num(s, nan=-np.inf)
    return 1.0 / (1 + int((s > s[a].max()).sum()))


def per_query(w: pd.DataFrame, cols) -> pd.DataFrame:
    out = []
    for (sp, q), g in w.groupby(["split", "qid"]):
        a = g.is_answer.to_numpy()
        if a.any():
            out.append(
                {
                    "split": sp,
                    "qid": q,
                    "hasN": "N" in g.formula.iloc[0],
                    **{c: rr(g[c].to_numpy(float), a) for c in cols},
                }
            )
    return pd.DataFrame(out).set_index(["split", "qid"])


def ci(x: np.ndarray, rng) -> str:
    bs = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    return f"{x.mean():+.3f} ({np.percentile(bs, 2.5):+.3f} .. {np.percentile(bs, 97.5):+.3f})"


def main() -> None:
    names = sys.argv[1:]
    ref = names[0]
    R = {n: per_query(load(n), ["sim_pf", "sim"]) for n in names}
    rows = []
    for n, r in R.items():
        for c in ("sim_pf", "sim"):
            m = r.groupby("split")[c].mean()
            cho = r[~r.hasN].groupby("split")[c].mean()
            rows.append(
                {
                    "run": n,
                    "score": "alone" if c == "sim_pf" else "combined",
                    "np": m.get("np_holdout"),
                    "nplib": m.get("nplib_holdout"),
                    "np CHO": cho.get("np_holdout"),
                    "nplib CHO": cho.get("nplib_holdout"),
                }
            )
    # ensemble of the last two runs: z-scored per query, equal weights, for both score kinds
    if len(names) >= 3:
        a, b = load(names[-2]), load(names[-1])
        d = a.merge(b[["qid", "ik14", "sim", "sim_pf"]], on=["qid", "ik14"], suffixes=("_a", "_b"))
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
        for c in ("sim_pf", "sim"):
            d[f"ens_{c}"] = d.groupby("qid")[f"{c}_a"].transform(z) + d.groupby("qid")[
                f"{c}_b"
            ].transform(z)
        d = d.rename(columns={"ens_sim_pf": "sim_pf_ens", "ens_sim": "sim_ens"})
        e = per_query(d, ["sim_pf_ens", "sim_ens"]).rename(
            columns={"sim_pf_ens": "sim_pf", "sim_ens": "sim"}
        )
        R[f"{names[-2]}+{names[-1]}"] = e
        for c in ("sim_pf", "sim"):
            m = e.groupby("split")[c].mean()
            cho = e[~e.hasN].groupby("split")[c].mean()
            rows.append(
                {
                    "run": f"{names[-2]}+{names[-1]}",
                    "score": "alone" if c == "sim_pf" else "combined",
                    "np": m.get("np_holdout"),
                    "nplib": m.get("nplib_holdout"),
                    "np CHO": cho.get("np_holdout"),
                    "nplib CHO": cho.get("nplib_holdout"),
                }
            )
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    rng = np.random.default_rng(0)
    print(f"\npaired vs {ref}:")
    for n, r in R.items():
        if n == ref:
            continue
        for c in ("sim_pf", "sim"):
            for sp in ("np_holdout", "nplib_holdout"):
                j = r.loc[sp][[c]].merge(
                    R[ref].loc[sp][[c]], left_index=True, right_index=True, suffixes=("", "_ref")
                )
                kind = "alone" if c == "sim_pf" else "combined"
                diff = ci((j[c] - j[c + "_ref"]).to_numpy(), rng)
                print(f"  {n:6s} {kind:8s} {sp:14s} {diff}")
    if len(names) >= 3:
        x, y = R[names[-2]], R[names[-1]]
        for sp in ("np_holdout", "nplib_holdout"):
            j = x.loc[sp][["sim"]].merge(
                y.loc[sp][["sim"]], left_index=True, right_index=True, suffixes=("", "_b")
            )
            a1, b1 = j.sim == 1, j.sim_b == 1
            print(
                f"{sp}: {names[-2]} vs {names[-1]} combined: rank-1 only {names[-2]} "
                f"{(a1 & ~b1).mean():.2f}, "
                f"only {names[-1]} {(b1 & ~a1).mean():.2f}, both {(a1 & b1).mean():.2f}; "
                f"rank corr {j.sim.corr(j.sim_b, 'spearman'):.2f}"
            )


if __name__ == "__main__":
    main()

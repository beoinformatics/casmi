"""Within-formula MRR of the step-0 variants (scripts/hshift_bound.py), alone and combined with
the peak-fragment models: D + physics (023) and D + Dphys + physics (024).

Combination as in the pipeline gate: per query, z(model) [+ z(model2), re-standardised] +
z(physics variant). Paired bootstrap (2,000 resamples of queries) against the `base` variant.

  python scripts/hshift_bound_report.py [--bound artifacts/cmp/hshift_bound.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {"D": "artifacts/cmp/peakatom_D.parquet", "Dphys": "artifacts/cmp/peakatom_Dphys.parquet"}


def z(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / (x.std() + 1e-9)


def rr(s: np.ndarray, a: np.ndarray) -> float:
    s = np.nan_to_num(s, nan=-np.inf)
    return 1.0 / (1 + int((s > s[a].max()).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bound", default="artifacts/cmp/hshift_bound.parquet")
    ap.add_argument("--gate", default="artifacts/cmp/count_var.parquet")
    a = ap.parse_args()
    path = Path(a.bound)
    if not path.exists():
        path = path.with_suffix(".partial.parquet")
    b = pd.read_parquet(path)
    variants = [c for c in b.columns if c not in ("qid", "ik14")]
    w = pd.read_parquet(a.gate, columns=["qid", "split", "ik14", "is_answer", "cos_vAll"])
    w = w.merge(b, on=["qid", "ik14"], how="inner")
    for name, p in MODELS.items():
        m = pd.read_parquet(p, columns=["qid", "ik14", "sim"]).drop_duplicates(["qid", "ik14"])
        w = w.merge(m.rename(columns={"sim": name}), on=["qid", "ik14"], how="left")
    done = w.groupby("qid").is_answer.transform("any")
    w = w[done]
    print(
        f"{w.qid.nunique()} queries ({path.name}); base == stored cos_vAll:",
        bool(np.allclose(w.base, w.cos_vAll, equal_nan=True)),
    )
    g = w.groupby("qid")
    zD, zP = g.D.transform(z), g.Dphys.transform(z)
    ens = (zD + zP).groupby(w.qid).transform(z)
    cols = {}
    for v in variants:
        zv = g[v].transform(z)
        cols[f"{v}|phys"] = w[v]
        cols[f"{v}|D+phys"] = zD + zv
        cols[f"{v}|D+Dphys+phys"] = ens + zv
    s = pd.DataFrame(cols).assign(qid=w.qid, split=w.split, ans=w.is_answer)
    rows = []
    for (sp, q), x in s.groupby(["split", "qid"]):
        a_ = x.ans.to_numpy()
        rows.append({"split": sp, "qid": q} | {c: rr(x[c].to_numpy(float), a_) for c in cols})
    r = pd.DataFrame(rows).set_index(["split", "qid"])
    combos = ["phys", "D+phys", "D+Dphys+phys"]
    pd.set_option("display.width", 200)
    for sp in ("np_holdout", "nplib_holdout"):
        rs = r.loc[sp]
        print(f"\n{sp} ({len(rs)} queries): MRR, and change vs base with 95 % interval")
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(rs), (2000, len(rs)))
        tab = []
        for v in variants:
            row = {"variant": v}
            for c in combos:
                d = (rs[f"{v}|{c}"] - rs[f"base|{c}"]).to_numpy()
                bs = d[idx].mean(1)
                row[c] = f"{rs[f'{v}|{c}'].mean():.3f}"
                if v != "base":
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    row[c] += f" {d.mean():+.3f} ({lo:+.3f}..{hi:+.3f})"
            tab.append(row)
        print(pd.DataFrame(tab).set_index("variant").to_string())


if __name__ == "__main__":
    main()

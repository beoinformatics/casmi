"""Two Learned Physics gate parquets on the same queries: within-formula MRR (0-1, higher is
better), physics alone and in the shipped form (D + Dphys + W x physics), new vs reference with
95 % bootstrap interval; plus a split by decoy type (queries whose decoys are training
molecules vs COCONUT-only), to see whether a gain is spectrum evidence or a library-membership
shortcut.

    python scripts/compare_gate_models.py build/gate_v7.parquet build/gate_w256s.parquet --w 1
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def rr(s, a):
    s = np.nan_to_num(s, nan=-np.inf)
    return 1 / (1 + int((s > s[a].max()).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--w", type=float, default=1.0)
    a = ap.parse_args()
    n = pd.read_parquet(a.new, columns=["qid", "ik14", "skipped", "curve_ll"])
    n = n[~n.skipped.astype(bool)].rename(columns={"curve_ll": "new"}).drop(columns="skipped")
    r = pd.read_parquet(a.ref, columns=["qid", "ik14", "curve_ll"]).rename(columns={"curve_ll": "ref"})
    w = pd.read_parquet("artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"])
    w = w.merge(n, on=["qid", "ik14"]).merge(r, on=["qid", "ik14"])
    for m in ("D", "Dphys"):
        p = pd.read_parquet(f"artifacts/cmp/peakatom_{m}.parquet", columns=["qid", "ik14", "sim"])
        w = w.merge(p.drop_duplicates(["qid", "ik14"]).rename(columns={"sim": m}), on=["qid", "ik14"], how="left")
    db = pd.read_parquet("artifacts/db/candidates.parquet", columns=["ik14", "in_train"])
    w["in_train"] = w.ik14.map(db.set_index("ik14").in_train).fillna(False)
    w = w[w.groupby("qid").is_answer.transform("any")]
    g = w.groupby("qid")
    ens = (g.D.transform(z) + g.Dphys.transform(z)).groupby(w.qid).transform(z)
    rows = []
    for qid, x in w.assign(ens=ens).groupby("qid"):
        a_ = x.is_answer.to_numpy()
        dec = x[~x.is_answer]
        rec = {"qid": qid, "split": x.split.iloc[0], "train_decoys": float(dec.in_train.mean()) if len(dec) else np.nan}
        for m in ("new", "ref"):
            v = x[m].to_numpy(float)
            rec[f"{m}|phys"] = rr(v, a_)
            rec[f"{m}|ship"] = rr(x.ens.to_numpy() + a.w * z(pd.Series(v)).to_numpy(), a_)
        rows.append(rec)
    r = pd.DataFrame(rows)
    rng = np.random.default_rng(0)

    def cell(x, c):
        d = (x[f"new|{c}"] - x[f"ref|{c}"]).to_numpy()
        lo, hi = np.percentile(d[rng.integers(0, len(d), (2000, len(d)))].mean(1), [2.5, 97.5])
        return f"{x[f'new|{c}'].mean():.3f} vs {x[f'ref|{c}'].mean():.3f} ({d.mean():+.3f}; {lo:+.3f}..{hi:+.3f})"

    print(f"within-formula MRR (0-1, higher is better): new vs ref (change; 95 % interval); shipped W {a.w}")
    groups = [("all", r)] + list(r.groupby("split"))
    med = r.train_decoys.median()
    groups += [
        (f"decoys mostly training molecules (> {med:.2f})", r[r.train_decoys > med]),
        (f"decoys mostly COCONUT-only (<= {med:.2f})", r[r.train_decoys <= med]),
    ]
    for name, x in groups:
        print(f"{name:42s} n={len(x):3d} | phys {cell(x, 'phys')} | shipped {cell(x, 'ship')}")


if __name__ == "__main__":
    main()

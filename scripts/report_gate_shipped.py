"""Within-formula MRR of a gate parquet (base vs variants), physics alone and in the shipped
024 form (D + Dphys + 0.5 physics), absolute and change with 95 % interval.

  python scripts/report_gate_shipped.py artifacts/cmp/X.parquet variant [variant ...]
"""

import sys

import numpy as np
import pandas as pd

NAMES = {"base": "Simple Physics", "curve": "Learned Physics"}


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def rr(s, a):
    s = np.nan_to_num(s, nan=-np.inf)
    return 1 / (1 + int((s > s[a].max()).sum()))


args = sys.argv[1:]
W = 0.5  # physics weight in the shipped form (024); --w X to change
if "--w" in args:
    i = args.index("--w")
    W = float(args[i + 1])
    del args[i : i + 2]
path, V = args[0], args[1:]
b = pd.read_parquet(path)
if "skipped" in b:
    b = b[~b.skipped.astype(bool)]
w = pd.read_parquet(
    "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
).merge(b, on=["qid", "ik14"])
for m in ("D", "Dphys"):
    p = pd.read_parquet(
        f"artifacts/cmp/peakatom_{m}.parquet", columns=["qid", "ik14", "sim"]
    ).drop_duplicates(["qid", "ik14"])
    w = w.merge(p.rename(columns={"sim": m}), on=["qid", "ik14"], how="left")
w = w[w.groupby("qid").is_answer.transform("any")]
g = w.groupby("qid")
ens = (g.D.transform(z) + g.Dphys.transform(z)).groupby(w.qid).transform(z)
cols = {}
for v in ["base", *V]:
    cols[f"{v}|phys"] = w[v]
    cols[f"{v}|ship"] = ens + W * g[v].transform(z)
out = []
for (sp, _q), x in w.assign(**cols).groupby(["split", "qid"]):
    a = x.is_answer.to_numpy()
    out.append({"split": sp, **{k: rr(x[k].to_numpy(float), a) for k in cols}})
r = pd.DataFrame(out)
rng = np.random.default_rng(0)
n = r.groupby("split").size().to_dict()
print(f"queries: {n}")
print(f"physics weight in the shipped form: {W}")
print(f"{'variant':16s} | np phys | np shipped | nplib phys | nplib shipped")
for v in ["base", *V]:
    cells = []
    for sp in ("np_holdout", "nplib_holdout"):
        x = r[r.split == sp]
        for c in ("phys", "ship"):
            xv = x[f"{v}|{c}"]
            if v == "base":
                cells.append(f"{xv.mean():.3f}")
                continue
            d = (xv - x[f"base|{c}"]).to_numpy()
            lo, hi = np.percentile(d[rng.integers(0, len(d), (2000, len(d)))].mean(1), [2.5, 97.5])
            cells.append(f"{xv.mean():.3f} ({d.mean():+.3f}; {lo:+.3f}..{hi:+.3f})")
    print(f"{NAMES.get(v, v):16s} | " + " | ".join(cells))

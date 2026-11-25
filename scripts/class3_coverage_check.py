"""Does PubChem's isomer coverage of a formula predict that a natural product is NOT in PubChem?
(user, 2026-11-24: a class-3 prior from formula coverage, without knowing the answer)

Population: COCONUT structures (artifacts/db_full: full PubChem 90M union COCONUT, flags
in_pubchem / in_coconut). Label: not in PubChem (= what a class-3 test molecule is).
Per COCONUT molecule: n_pc = PubChem structures with its formula (IK14-distinct rows of db_full
with in_pubchem). Size control: heavy atoms and rings-plus-double-bonds (DBE) of the formula; the
"expected isomer" yardstick is the median n_pc of formulas with the same heavy-atom count and DBE,
so coverage = n_pc / that median.

Reported: P(not in PubChem) by bins of n_pc, of coverage, and within heavy-atom bins; AUC of
-log n_pc and of -coverage for the label (0.5 = no signal, higher = better).

    python scripts/class3_coverage_check.py
"""

from __future__ import annotations

import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DB = "artifacts/db_full/candidates.parquet"
_E = re.compile(r"([A-Z][a-z]?)(\d*)")
VAL = {"C": 4, "N": 3, "P": 3, "H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1}


def heavy_dbe(f: str):
    c = {}
    for e, n in _E.findall(re.sub(r"[+-]\d*$", "", f)):
        c[e] = c.get(e, 0) + (int(n) if n else 1)
    heavy = sum(v for e, v in c.items() if e != "H")
    # DBE = 1 + sum over atoms of n * (valence - 2) / 2 (O, S count as divalent)
    dbe = 1 + sum(v * (VAL.get(e, 2) - 2) for e, v in c.items()) / 2
    return heavy, dbe


def auc(score, y):
    s = pd.Series(score)
    r = s.rank().to_numpy()  # average ranks for ties
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    t0 = time.time()
    pf = pq.ParquetFile(DB)
    coco = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["ik14", "formula", "in_pubchem", "in_coconut"])
        m = t.column("in_coconut").to_numpy(zero_copy_only=False)
        if m.any():
            coco.append(t.filter(m).to_pandas())
    coco = pd.concat(coco).drop_duplicates("ik14")
    forms = set(coco.formula)
    print(f"COCONUT structures {len(coco)}, formulas {len(forms)}, {time.time() - t0:.0f} s", flush=True)
    cnt: Counter = Counter()
    allcnt: Counter = Counter()  # every PubChem formula, for the expected-isomer yardstick
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["formula", "in_pubchem"]).to_pandas()
        t = t[t.in_pubchem]
        allcnt.update(t.formula.value_counts().to_dict())
    for f in forms:
        cnt[f] = allcnt.get(f, 0)
    print(f"PubChem formulas {len(allcnt)}, {time.time() - t0:.0f} s", flush=True)

    # yardstick: median PubChem isomer count of all PubChem formulas with the same (heavy, DBE)
    af = pd.DataFrame({"formula": list(allcnt), "n": list(allcnt.values())})
    hd = np.array([heavy_dbe(f) for f in af.formula])
    af["heavy"], af["dbe"] = hd[:, 0], hd[:, 1]
    ref = af.groupby(["heavy", "dbe"]).n.median()

    c = coco.copy()
    c["n_pc"] = c.formula.map(cnt).astype(float)
    hd = np.array([heavy_dbe(f) for f in c.formula])
    c["heavy"], c["dbe"] = hd[:, 0], hd[:, 1]
    c["ref"] = [ref.get((h, d), np.nan) for h, d in zip(c.heavy, c.dbe, strict=True)]
    c["coverage"] = c.n_pc / c.ref
    y = ~c.in_pubchem.to_numpy()
    print(f"\nCOCONUT not in PubChem: {y.mean():.1%} of {len(c)}")
    print("AUC for 'not in PubChem' (0.5 = no signal, higher better):")
    print(f"  -log(1 + n_pc)        {auc(-np.log1p(c.n_pc.to_numpy()), y):.3f}")
    ok = np.isfinite(c.coverage.to_numpy())
    print(f"  -coverage             {auc(-c.coverage.to_numpy()[ok], y[ok]):.3f}  (n={ok.sum()})")
    print(f"  heavy atoms (size)    {auc(c.heavy.to_numpy(), y):.3f}")

    def table(col, bins, labels):
        g = pd.cut(c[col], bins, labels=labels, right=False)
        t = c.assign(y=y).groupby(g, observed=True).agg(n=("y", "size"), not_in_pubchem=("y", "mean"))
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nBy PubChem isomer count of the formula (share not in PubChem, higher = more class-3-like):")
    table("n_pc", [0, 1, 2, 5, 20, 100, 1000, np.inf], ["0", "1", "2-4", "5-19", "20-99", "100-999", "1000+"])
    print("\nBy coverage = n_pc / median for the same heavy-atom count and DBE:")
    table("coverage", [0, 0.01, 0.1, 0.3, 1, 3, 10, np.inf],
          ["<0.01", "0.01-0.1", "0.1-0.3", "0.3-1", "1-3", "3-10", "10+"])  # fmt: skip
    print("\nWithin size bins: AUC of -log(1 + n_pc)")
    for lo, hi in [(0, 20), (20, 30), (30, 40), (40, 60), (60, 200)]:
        s = (c.heavy >= lo) & (c.heavy < hi)
        if s.sum() > 100 and 0 < y[s].mean() < 1:
            print(f"  heavy {lo}-{hi - 1}: n={s.sum():6d}  not in PubChem {y[s].mean():.1%}  "
                  f"AUC {auc(-np.log1p(c.n_pc[s].to_numpy()), y[s]):.3f}")  # fmt: skip
    c.to_parquet("artifacts/class3_coverage.parquet", index=False)
    print(f"-> artifacts/class3_coverage.parquet  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

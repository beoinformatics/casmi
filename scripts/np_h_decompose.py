"""Where does the MRR go? LB-gap decomposition on np-h (10 Dec).

For a version's np-h outputs (build/np_h_out/<v>/nph_<v>_<cond>.csv: top-25 lists per query under
c1 / c2 / c2-far), each query's reciprocal rank (MRR@25, ties as listed) is compared with three
oracles that fix one thing and keep everything else:

  formula oracle  the answer's formula group moved to the top of the list (group order kept):
                  what perfect formula choice would give
  isomer oracle   the answer moved to the first slot of its formula group (groups kept):
                  what perfect isomer choice within the formula would give
  both            answer at rank 1 whenever it is in the list

Queries whose answer is not in the top 25 are split by whether the answer's formula is in the
list (formula found, isomer missing) or not (formula missing). Library-hit queries (a library
match above the hit threshold, diagnostics n_hits > 0) are reported separately.

    python scripts/np_h_decompose.py --version 026r
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import chem

RDLogger.DisableLog("rdApp.*")


@lru_cache(maxsize=None)
def ident(smi: str) -> tuple[str | None, str | None]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    return chem.inchikey14(smi), CalcMolFormula(m)


def analyse(lst: list[str], ans_ik: str, ans_f: str) -> dict:
    ids = [ident(s) for s in lst[:25]]
    iks = [i for i, _ in ids]
    fs = [f for _, f in ids]
    pos = next((j for j, k in enumerate(iks) if k == ans_ik), None)
    rr = 0.0 if pos is None else 1.0 / (pos + 1)
    f_in = ans_f in fs
    if pos is None:
        return {"rr": 0.0, "rr_formula": 0.0, "rr_isomer": 0.0, "rr_both": 0.0,
                "bucket": "answer missing, formula in list" if f_in else "answer missing, formula missing",
                "top1_same_formula": bool(fs and fs[0] == ans_f)}  # fmt: skip
    # formula oracle: answer's formula group first (its internal order kept)
    grp = [j for j, f in enumerate(fs) if f == ans_f]
    rr_f = 1.0 / (grp.index(pos) + 1)
    # isomer oracle: answer swapped to the first slot of its group
    rr_i = 1.0 / (grp[0] + 1)
    if pos == 0:
        bucket = "rank 1"
    elif fs[0] != ans_f:
        bucket = "wrong formula at rank 1"
    else:
        bucket = "same-formula isomer at rank 1"
    return {"rr": rr, "rr_formula": rr_f, "rr_isomer": rr_i, "rr_both": 1.0, "bucket": bucket,
            "top1_same_formula": fs[0] == ans_f}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="026r")
    a = ap.parse_args()
    ans = pd.read_csv("artifacts/np_h/answers.csv").set_index("molecule_id")
    ans["formula"] = [ident(s)[1] for s in ans.smiles]
    diag = pd.read_csv(f"build/np_h_out/{a.version}/diagnostics.csv").set_index("molecule_id")
    rows = []
    for cond in ("c1", "c2", "c2-far"):
        sub = pd.read_csv(f"build/np_h_out/{a.version}/nph_{a.version}_{cond}.csv", keep_default_na=False)
        for mid, raw in zip(sub.molecule_id, sub.smiles, strict=True):
            if mid not in ans.index:
                continue
            r = analyse([x for x in str(raw).split(";") if x], ans.ik14[mid], ans.formula[mid])
            hit = float(diag.n_hits.get(mid, 0) or 0) > 0 if cond == "c1" else False
            rows.append({"cond": cond, "molecule_id": mid, "split": ans.split[mid], "lib_hit": hit, **r})
    d = pd.DataFrame(rows)
    d.to_parquet(f"build/np_h_decompose_{a.version}.parquet")
    print(f"version {a.version}: {d.molecule_id.nunique()} queries x 3 conditions; MRR@25, higher is better\n")
    print("== MRR now and with one thing fixed (oracles); gain = what that part costs")
    t = d.groupby("cond")[["rr", "rr_formula", "rr_isomer", "rr_both"]].mean()
    t["formula gain"] = t.rr_formula - t.rr
    t["isomer gain"] = t.rr_isomer - t.rr
    t["both gain"] = t.rr_both - t.rr
    t["answer missing (1 - in list)"] = 1 - d.assign(inl=d.bucket.str.startswith("answer missing") == False).groupby("cond").inl.mean()  # noqa: E712
    print(t.round(3).to_string())
    print("\n== where each query's rank 1 goes (% of queries)")
    print((pd.crosstab(d.cond, d.bucket, normalize="index") * 100).round(1).to_string())
    print("\n== MRR loss (1 - rr) by bucket, share of the total loss per condition (%)")
    d["loss"] = 1 - d.rr
    print((d.pivot_table(index="cond", columns="bucket", values="loss", aggfunc="sum")
           .div(d.groupby("cond").loss.sum(), axis=0) * 100).round(1).to_string())
    print("\n== by split (c2-far, the class-2-like condition)")
    s = d[d.cond == "c2-far"]
    print((pd.crosstab(s.split, s.bucket, normalize="index") * 100).round(1).to_string())
    c1 = d[d.cond == "c1"]
    print(f"\n== c1: library-hit queries {c1.lib_hit.mean():.1%}; MRR hit {c1[c1.lib_hit].rr.mean():.3f} vs no hit {c1[~c1.lib_hit].rr.mean():.3f}")


if __name__ == "__main__":
    main()

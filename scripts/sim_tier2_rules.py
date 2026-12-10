"""Replay tier-2 slot / promotion rules offline from pipeline diagnostics (6 Dec).

usage: python scripts/sim_tier2_rules.py build/smoke_033/c2_200 build/smoke_033/c2out_200
Each run dir holds sub.csv + diagnostics.csv written with the margin-rule logging (t2_rel,
t2_extra, main_list). Reports MRR@25 (higher is better) per run for a grid of rules.
"""
import sys

import numpy as np
import pandas as pd

from casmi import chem

ans = pd.read_csv("artifacts/np_h/answers.csv").set_index("molecule_id").ik14
_ik = {}


def ik(s):
    if s not in _ik:
        _ik[s] = chem.inchikey14(s)
    return _ik[s]


def merged(main, extra, slots, promote):
    out = list(main)
    for slot, s in zip(sorted(slots), extra[: len(slots)], strict=False):
        out.insert(min(slot - 1, len(out)), s)
    if promote and extra:
        out = [extra[0]] + [x for x in out if x != extra[0]]
    return out[:25]


def rr(lst, truth):
    for i, s in enumerate(lst, 1):
        if ik(s) == truth:
            return 1.0 / i
    return 0.0


GENTLE, AGG = (4, 8, 12, 16, 20), (2, 4, 6, 8, 10)
runs = {}
for d in sys.argv[1:]:
    dg = pd.read_csv(f"{d}/diagnostics.csv")
    sub = pd.read_csv(f"{d}/sub.csv").set_index("molecule_id").smiles
    runs[d] = (dg, sub)
    rel = dg.t2_rel.to_numpy(float) if "t2_rel" in dg else np.array([])
    q = np.nanpercentile(rel[np.isfinite(rel)], [10, 25, 50, 75, 90, 95]) if len(rel) else []
    print(f"{d}: {len(dg)} molecules, gated {int(dg.main_list.isna().sum())}, rel pct 10/25/50/75/90/95 = "
          f"{np.round(q, 3)}")
P = [None, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
A = [None, -0.05, 0.0, 0.05, 0.1, 0.2]
rows = []
for p in P:
    for a in A:
        row = {"promote_rel": p, "aggr_rel": a}
        for d, (dg, sub) in runs.items():
            s, n_pr = [], 0
            for r in dg.itertuples(index=False):
                truth = ans[r.molecule_id]
                if not isinstance(r.main_list, str):  # gated (library hit) or no tier 2
                    s.append(rr(sub[r.molecule_id].split(";"), truth))
                    continue
                main = r.main_list.split(";")
                extra = r.t2_extra.split(";") if isinstance(r.t2_extra, str) and r.t2_extra else []
                rel = r.t2_rel
                aggr = a is not None and rel > a
                prom = p is not None and rel > p
                n_pr += prom
                s.append(rr(merged(main, extra, AGG if aggr else GENTLE, prom), truth))
            row[d.split("/")[-1]] = round(float(np.mean(s)), 4)
            row[d.split("/")[-1] + "_npromo"] = n_pr
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

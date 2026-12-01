"""Apply the LB-fitted query weights (scripts/lb_query_weights.py, lam 1) to every model with stored
per-query results: c2 window rank (artifacts/cmp) and within-formula rank (gate files, weights
renormalised over the 355 queries with isomers). "LB-weighted" = weighted MRR@25 (higher better),
for the five fitting methods equal to their LB by construction.

    python scripts/lb_weighted_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from lb_query_weights import METHODS, fit, rr_matrix  # noqa: E402
from np_h_model_table import WINDOW, rr_of  # noqa: E402


def main() -> None:
    R, _ = rr_matrix()
    w = pd.Series(fit(R.to_numpy(), np.array(list(METHODS.values())), 1.0, False), index=R.index)
    out = []
    base = None
    for m in WINDOW:
        if not Path(f"artifacts/cmp/{m}.parquet").exists():
            continue
        d = pd.read_parquet(f"artifacts/cmp/{m}.parquet",
                            columns=["qid", "ik14", "formula", "is_answer", "sim"]).drop_duplicates(["qid", "ik14"])  # noqa: E501
        if base is None:
            base = d[["qid", "ik14", "formula", "is_answer"]]
        rr = d.groupby("qid").apply(lambda g: rr_of(g, "sim"))
        ww = w.reindex(rr.index).fillna(0)
        out.append({"kind": "window", "model": m, "uniform": rr.mean(),
                    "LB-weighted": float((ww * rr).sum() / ww.sum()),
                    "LB": METHODS.get(m, np.nan)})  # fmt: skip
    import glob

    for f in sorted(glob.glob("build/gate_*.parquet") + glob.glob("build/fw_gate_*.parquet")):
        if any(x in f for x in ("partial", "dev", "smoke")):
            continue
        col = "fw_ll" if "fw_gate" in f else "curve_ll"
        g0 = pd.read_parquet(f)
        if col not in g0:
            continue
        g0 = g0[["qid", "ik14", col]].merge(base, on=["qid", "ik14"])
        rr = {}
        for q, g in g0.groupby("qid"):
            fa = g.formula[g.is_answer]
            if len(fa):
                iso = g[g.formula == fa.iloc[0]]
                if len(iso) >= 2:
                    rr[q] = rr_of(iso, col)
        rr = pd.Series(rr)
        ww = w.reindex(rr.index).fillna(0)
        out.append({"kind": "within formula", "model": Path(f).stem, "uniform": rr.mean(),
                    "LB-weighted": float((ww * rr).sum() / ww.sum()), "LB": np.nan})  # fmt: skip
    t = pd.DataFrame(out).sort_values(["kind", "LB-weighted"], ascending=[True, False])
    print("MRR@25 (higher better); LB-weighted = query weights fitted to 5 LB scores")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""LB predictor for the 026r stack family (29 Nov): query-cell weights fitted to 7 LB scores.

Cells: the cached 026r validation queries as c1 and c2-sim (answer's library scores removed), as
scripts/greedy_lb_subset.py. Per cell, the reciprocal rank (MRR@25) of each LB-scored variant,
rebuilt from the caches:
  026r   cached final score (reproduces 026r for ~96 % of queries)
  028g   hybrid Learned Physics: phys + (curve_ll hybrid - curve_ll w256) from the gate files
         (build/gate_hybrid_w256_v4 vs build/gate_w256s, per candidate), window score rebuilt as
         combine_scores + sd z(LP) + sd z(FW)
  028d   026r + cross-polarity term (x_cos, center 0.076, scale 0.186, w 1)
  028h   both
  probes 026r restricted to its stratum (others blank): negative 0.224, weak positive 0.127,
         strong positive 0.016
Weights: max-entropy (scripts/lb_query_weights.fit), sigma 0.035; leave-one-equation-out.
MRR@25 shares, higher better.

    python scripts/lb_stack_fit.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from greedy_lb_subset import cells as stratum_cells  # noqa: E402
from lb_query_weights import fit  # noqa: E402
from lp_refmix_eval import zt  # noqa: E402
from unified_lib_eval import final_rank, lib_scores  # noqa: E402

from casmi.candidates.learned import combine_scores  # noqa: E402

LB = {"026r": 0.368, "028g": 0.372, "028d": 0.334, "028h": 0.344,
      "probe neg": 0.224, "probe weak": 0.127, "probe poshit": 0.016}  # fmt: skip


def variant_rr() -> pd.DataFrame:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))].merge(lib_scores(), on=["qid", "ik14"], how="left")
    x = pd.read_parquet("artifacts/cache/xpol_window_cands.parquet")[["qid", "ik14", "x_cos"]]
    w = w.merge(x, on=["qid", "ik14"], how="left")
    h = pd.read_parquet("build/gate_hybrid_w256_v4.parquet", columns=["qid", "ik14", "curve_ll"])
    b = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "curve_ll"])
    d = h.merge(b, on=["qid", "ik14"], suffixes=("_h", "_b"))
    d["dlp"] = d.curve_ll_h - d.curve_ll_b
    w = w.merge(d[["qid", "ik14", "dlp"]], on=["qid", "ik14"], how="left")
    w["u_x"] = ((w.x_cos - 0.076) / 0.186).fillna(0.0)
    rows = []
    for cond in ("c1", "c2"):
        for q, g in w.groupby("qid"):
            ans = g.is_answer.to_numpy()
            ik, f = g.ik14.to_numpy(), g.final.to_numpy(float)
            L, ux = g.L.to_numpy(float).copy(), g.u_x.to_numpy().copy()
            if cond == "c2":
                L[ans], ux[ans] = np.nan, 0.0
            s0 = combine_scores(g.sim1.to_numpy(float), g.sim2.to_numpy(float))
            ph, fw = g.phys.to_numpy(float), g.fw.to_numpy(float)
            top = np.flatnonzero(np.isfinite(ph) | np.isfinite(fw))
            fh = f.copy()
            if len(top) >= 2:
                p2 = ph + np.nan_to_num(g.dlp.to_numpy(float))
                sd0 = s0[top].std()
                fh[top] = s0[top] + sd0 * zt(p2[top]) + sd0 * zt(fw[top])
            s = f.std() if f.std() > 0 else 1.0
            sh = fh.std() if fh.std() > 0 else 1.0
            r = {}
            for v, sc in (("026r", f), ("028g", fh), ("028d", f + s * ux), ("028h", fh + sh * ux)):
                rk = final_rank(ik, sc, L, ans)
                r[v] = 1 / rk if rk <= 25 else 0.0
            rows.append({"qid": q, "cond": cond, **r})
    return pd.DataFrame(rows)


def main() -> None:
    v = variant_rr()
    st = stratum_cells()[["qid", "cond", "stratum"]]
    d = v.merge(st, on=["qid", "cond"])
    for p, s in (("probe neg", "neg"), ("probe weak", "weak"), ("probe poshit", "poshit")):
        d[p] = np.where(d.stratum == s, d["026r"], 0.0)
    names = list(LB)
    X, lb = d[names].to_numpy(float), np.array([LB[n] for n in names])
    w = fit(X, lb, 1.0, False)
    print(f"{len(d)} cells x {len(names)} LB equations; MRR@25 (higher better); effective cells "
          f"{1 / np.sum(w ** 2):.0f}")  # fmt: skip
    loo = []
    for j in range(len(names)):
        keep = [k for k in range(len(names)) if k != j]
        loo.append(float(fit(X[:, keep], lb[keep], 1.0, False) @ X[:, j]))
    t = pd.DataFrame({"LB": lb, "uniform": X.mean(0), "fitted": w @ X, "leave-one-out": loo},
                     index=names)  # fmt: skip
    t["LOO error"] = t["leave-one-out"] - t.LB
    print(t.round(3).to_string())
    print(f"mean |LOO error| over the 4 submissions: "
          f"{t.loc[['026r', '028g', '028d', '028h'], 'LOO error'].abs().mean():.3f}")  # fmt: skip
    d.assign(w=w).to_csv("build/lb_stack_fit_cells.csv", index=False)
    print(f"kept-cell c1 share {np.sum(w * (d.cond == 'c1')):.2f}; strata "
          + ", ".join(f"{s} {np.sum(w * (d.stratum == s)):.2f}" for s in ("neg", "weak", "poshit")))


if __name__ == "__main__":
    main()

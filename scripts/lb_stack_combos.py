"""Predicted LB of combinations on top of 028g (hybrid LP), with the lb_stack_fit.py cell weights
(29 Nov). Variants rebuilt per cell as in lb_stack_fit.py / np_h_proxy_table.py. MRR@25, higher
better; predicted LB = weighted MRR over the cells.

    python scripts/lb_stack_combos.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from lb_lr_eval_helpers import llr_table  # noqa: E402
from lp_refmix_eval import zt  # noqa: E402
from np_h_proxy_table import ordered  # noqa: E402
from unified_lib_eval import lib_scores  # noqa: E402

from casmi.candidates.learned import combine_scores  # noqa: E402


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))].merge(lib_scores(), on=["qid", "ik14"], how="left")
    h = pd.read_parquet("build/gate_hybrid_w256_v4.parquet", columns=["qid", "ik14", "curve_ll"])
    b = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "curve_ll"])
    d = h.merge(b, on=["qid", "ik14"], suffixes=("_h", "_b"))
    d["dlp"] = d.curve_ll_h - d.curve_ll_b
    w = w.merge(d[["qid", "ik14", "dlp"]], on=["qid", "ik14"], how="left").reset_index(drop=True)
    w["llr_lib"] = llr_table(w)
    rows = []
    for cond in ("c1", "c2"):
        for q, g in w.groupby("qid"):
            ans = g.is_answer.to_numpy()
            ik, f = g.ik14.to_numpy(), g.final.to_numpy(float)
            L, ll = g.L.to_numpy(float).copy(), g.llr_lib.to_numpy().copy()
            if cond == "c2":
                L[ans], ll[ans] = np.nan, 0.0
            s0 = combine_scores(g.sim1.to_numpy(float), g.sim2.to_numpy(float))
            ph, fw = g.phys.to_numpy(float), g.fw.to_numpy(float)
            top = np.flatnonzero(np.isfinite(ph) | np.isfinite(fw))
            fh = f.copy()
            if len(top) >= 2:
                sd0 = s0[top].std()
                fh[top] = (s0[top] + sd0 * zt((ph + np.nan_to_num(g.dlp.to_numpy(float)))[top])
                           + sd0 * zt(fw[top]))  # fmt: skip
            sh = fh.std() if fh.std() > 0 else 1.0
            var = {"026r": (f, ""), "028g": (fh, ""), "028g + alternation": (fh, "alternate"),
                   "028g + calibrated ratio": (fh + 0.25 * sh * ll, ""),
                   "028g + both": (fh + 0.25 * sh * ll, "alternate")}  # fmt: skip
            for v, (sc, mode) in var.items():
                rk = ordered(ik, sc, L, ans, mode)
                rows.append({"qid": q, "cond": cond, "v": v, "rr": 1 / rk if rk <= 25 else 0.0})
    r = pd.DataFrame(rows)
    wf = pd.read_csv("build/lb_stack_fit_cells.csv")[["qid", "cond", "w"]]
    r = r.merge(wf, on=["qid", "cond"], how="left").fillna({"w": 0.0})
    t = r.groupby("v", sort=False).apply(lambda g: pd.Series({
        "uniform": g.rr.mean(), "predicted LB": (g.w * g.rr).sum() / g.w.sum()}))  # fmt: skip
    t["vs 028g"] = t["predicted LB"] - t.loc["028g", "predicted LB"]
    print("MRR@25 (higher better); predicted LB with the lb_stack_fit weights")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

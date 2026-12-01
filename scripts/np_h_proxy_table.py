"""Today's (28 Nov) approaches scored on the np-h proxy (until the np-h kernels report).

Proxy = the cells (query x condition c1 / c2-sim) that scripts/greedy_lb_subset.py kept so that
026r's rebuilt results match its LB probe split (build/greedy_lb_subset.csv). Each approach is
re-ranked per cell exactly as in its own script; the table gives MRR@25 (higher better) on all
cells, on the proxy, and the proxy difference to today. The proxy is fitted to 026r alone (so
"today" matches the LB by construction) and has no c2-far cells.

    python scripts/np_h_proxy_table.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from lib_lr_eval import apply, log_lr  # noqa: E402
from lp_refmix_eval import zt  # noqa: E402
from unified_lib_eval import HIT, final_rank, lib_scores  # noqa: E402

from casmi.candidates.learned import combine_scores  # noqa: E402


def ordered(ik, score, L, ans, mode=""):
    if mode != "alternate":
        return final_rank(ik, score, L, ans)
    hit = np.isfinite(L) & (L >= HIT)
    hk = list(ik[hit][np.argsort(-L[hit], kind="stable")])
    a = [k for k in ik[np.argsort(-score, kind="stable")] if k not in set(hk)]
    lst = [v for p in zip(hk, a, strict=False) for v in p] + hk[len(a):] + a[len(hk):]
    seen = []
    for k in lst:
        if k not in seen:
            seen.append(k)
    an = set(ik[ans])
    return next((i + 1 for i, k in enumerate(seen) if k in an), 10_000)


def refmix(g, col, ph, fw, s0, f, top, ans, cond):
    p = ph.copy()
    m = g[col].to_numpy(float)
    use = np.isfinite(m) & ~(ans if cond == "c2" else np.zeros(len(g), bool))
    p[use] = m[use]
    r = f.copy()
    if len(top) >= 2:
        sd0 = s0[top].std()
        r[top] = s0[top] + sd0 * zt(p[top]) + sd0 * zt(fw[top])
    return r


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))].merge(lib_scores(), on=["qid", "ik14"], how="left")
    x = pd.read_parquet("artifacts/cache/xpol_window_cands.parquet")[["qid", "ik14", "x_cos"]]
    w = w.merge(x, on=["qid", "ik14"], how="left")
    rm = pd.read_parquet("artifacts/cache/lp_refmix.parquet")
    av = pd.read_parquet("artifacts/cache/lp_refmix_avg.parquet")[["qid", "ik14", "lam-1.0"]]
    w = w.merge(rm, on=["qid", "ik14"], how="left").merge(av, on=["qid", "ik14"], how="left")
    w = w.reset_index(drop=True)
    wrong = w.L.notna() & ~w.is_answer & (w.L < HIT)
    med, sd = w.loc[wrong, "L"].median(), w.loc[wrong, "L"].std()
    w["u_lib"] = ((w.L - med) / sd).fillna(0.0)
    w["u_x"] = ((w.x_cos - 0.076) / 0.186).fillna(0.0)
    w["llr_lib"], w["llr_x"] = 0.0, 0.0
    for split in w.split.unique():  # cross-fitted as lib_lr_eval.py
        fit, tgt = w.split != split, w.split == split
        for col, out in (("L", "llr_lib"), ("x_cos", "llr_x")):
            t = log_lr(w.loc[fit & w.is_answer, col].dropna().to_numpy(),
                       w.loc[fit & ~w.is_answer, col].dropna().to_numpy())  # fmt: skip
            w.loc[tgt, out] = apply(t, w.loc[tgt, col].to_numpy(float))

    rows = []
    for cond in ("c1", "c2"):
        for q, g in w.groupby("qid"):
            ans = g.is_answer.to_numpy()
            ik, f = g.ik14.to_numpy(), g.final.to_numpy(float)
            L = g.L.to_numpy(float).copy()
            ul, ux = g.u_lib.to_numpy().copy(), g.u_x.to_numpy().copy()
            ll, lx = g.llr_lib.to_numpy().copy(), g.llr_x.to_numpy().copy()
            if cond == "c2":
                L[ans], ul[ans], ux[ans], ll[ans], lx[ans] = np.nan, 0, 0, 0, 0
            s = f.std() if f.std() > 0 else 1.0
            s0 = combine_scores(g.sim1.to_numpy(float), g.sim2.to_numpy(float))
            ph, fw = g.phys.to_numpy(float), g.fw.to_numpy(float)
            top = np.flatnonzero(np.isfinite(ph) | np.isfinite(fw))

            rm25 = refmix(g, "lam0.25", ph, fw, s0, f, top, ans, cond)
            rmav = refmix(g, "lam-1.0", ph, fw, s0, f, top, ans, cond)
            var = {
                "today (026r)": (f, ""),
                "cross-polarity term (028d)": (f + s * ux, ""),
                "library term, linear w 0.5": (f + 0.5 * s * ul, ""),
                "library term, floor 0.5": (f + s * np.maximum(np.nan_to_num(L) - 0.5, 0) / sd, ""),
                "calibrated library ratio w 0.25": (f + 0.25 * s * ll, ""),
                "calibrated library + xpol ratio w 0.1": (f + 0.1 * s * (ll + lx), ""),
                "references blended into LP, lam 0.25": (rm25, ""),
                "references blended into LP, equal average": (rmav, ""),
                "hits alternate with the window": (f, "alternate"),
            }
            for v, (sc, mode) in var.items():
                rk = ordered(ik, sc, L, ans, mode)
                rows.append({"qid": q, "cond": cond, "split": g.split.iloc[0], "v": v,
                             "rr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
    r = pd.DataFrame(rows)
    keep = pd.read_csv("build/greedy_lb_subset.csv")[["qid", "cond", "kept"]]
    r = r.merge(keep, on=["qid", "cond"], how="left")
    r["kept"] = r.kept.fillna(False).astype(bool)
    wf = pd.read_csv("build/lb_stack_fit_cells.csv")[["qid", "cond", "w"]]
    r = r.merge(wf, on=["qid", "cond"], how="left")
    r["w"] = r.w.fillna(0.0)
    t = pd.DataFrame({
        "all cells": r.groupby("v", sort=False).rr.mean(),
        "c1": r[r.cond == "c1"].groupby("v", sort=False).rr.mean(),
        "c2-sim": r[r.cond == "c2"].groupby("v", sort=False).rr.mean(),
        "np-h proxy": r[r.kept].groupby("v", sort=False).rr.mean(),
    })  # fmt: skip
    t["proxy vs today"] = t["np-h proxy"] - t.loc["today (026r)", "np-h proxy"]
    t["predicted LB"] = r.groupby("v", sort=False).apply(lambda g: (g.w * g.rr).sum() / g.w.sum())
    t["vs 026r"] = t["predicted LB"] - t.loc["today (026r)", "predicted LB"]
    print(f"MRR@25 (higher better); proxy = {int(r[r.v == 'today (026r)'].kept.sum())} kept cells")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

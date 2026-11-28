"""Formula-word weight for negative-mode spectra (2026-11-28).

lp_polarity_eval.py: FW ranks isomers worse on negative spectra (top-1 0.21 vs 0.29 positive). Here
the 026r window score is rebuilt exactly from the cached columns (z-sum of sim1 / sim2 =
combine_scores, then + sd x z(LP) + sd x z(FW) over the rescored rows; reproduces `final` for
99.7 % of queries) and the FW term is recomputed as a weighted mean over the query's spectra with
weight w_neg for negative spectra (1 for positive). w_neg 0 on an all-negative query = FW off.

Metrics: answer's window rank, top-1 / MRR@25 (shares 0-1, higher better), by split and polarity
mix, with the paired difference to w_neg 1 (today).

    python scripts/fw_neg_weight_eval.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from casmi.candidates.learned import combine_scores

W_NEG = (1.0, 0.5, 0.25, 0.0)


def zt(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.sum() < 2 or np.nanstd(v) == 0:
        return np.zeros(len(v))
    return np.where(ok, (v - np.nanmean(v)) / np.nanstd(v), 0.0)


def fw_weighted(g: pd.DataFrame, neg: np.ndarray, w_neg: float) -> np.ndarray:
    wt = np.where(neg, w_neg, 1.0)
    out = np.full(len(g), np.nan)
    for i, (each, one) in enumerate(zip(g.fw_each, g.fw, strict=True)):
        x = np.asarray(each, float) if isinstance(each, np.ndarray) else np.array([one], float)
        if len(x) != len(wt):
            x = np.full(len(wt), one)
        ok = np.isfinite(x) & (wt > 0)
        if ok.any():
            out[i] = float((x[ok] * wt[ok]).sum() / wt[ok].sum())
    return out


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    rows = []
    for q, g in w.groupby("qid"):
        a = g.is_answer.to_numpy()
        if not a.any():
            continue
        meta = json.loads(g.spec_meta.iloc[0])
        neg = np.array([m == "negative" for m in meta["modes"]])
        mix = "all negative" if neg.all() else ("mixed" if neg.any() else "all positive")
        s0 = combine_scores(g.sim1.to_numpy(float), g.sim2.to_numpy(float))
        ph, fw0 = g.phys.to_numpy(float), g.fw.to_numpy(float)
        top = np.flatnonzero(np.isfinite(ph) | np.isfinite(fw0))
        for wn in W_NEG:
            f = s0.copy()
            if len(top) >= 2:
                sd = s0[top].std()
                fw = fw_weighted(g, neg, wn) if wn != 1.0 else fw0
                f[top] = s0[top] + sd * zt(ph[top]) + sd * zt(fw[top])
            rk = 1 + int((f[~a] >= f[a].max()).sum())
            rows.append({"qid": q, "split": g.split.iloc[0], "mix": mix, "w_neg": wn,
                         "top1": rk == 1, "mrr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
    d = pd.DataFrame(rows)
    base = d[d.w_neg == 1.0].set_index("qid")
    d["d_mrr"] = d.mrr.to_numpy() - base.loc[d.qid, "mrr"].to_numpy()
    print("answer's window rank (026r c1 windows); shares 0-1, higher better; d_mrr = vs w_neg 1")
    for keys in (["split", "w_neg"], ["mix", "w_neg"]):
        t = d.groupby(keys)[["top1", "mrr", "d_mrr"]].mean()
        t["n"] = d.groupby(keys).size()
        print(t.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()

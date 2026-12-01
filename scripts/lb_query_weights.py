"""Query weights that make validation reproduce the LB (user, 2026-11-28).

N methods with stored per-query results on one validation superset (np-h queries, c2 window rank of
the model score, artifacts/cmp) and N public LB scores (submissions that ran that model alone):
gpu3 (008: 0.247), C (020: 0.283), v2 (018: 0.282), D (019: 0.288), E (021: 0.290). Weights w over
queries (w >= 0, sum 1) minimise
    sum_m ((sum_q w_q rr_{q,m} - LB_m) / sigma)^2 + lam * KL(w || uniform),   sigma = 0.035
(maximum entropy: as uniform as the LB allows; without the KL term 5 equations are matched by a
handful of queries). Variant "+ zero cell": one extra pseudo-query with rr 0 for every method
(molecules no method can find), its weight free.
Reports fitted vs LB, leave-one-method-out predictions, effective sample size, and which query
features gain weight.

    python scripts/lb_query_weights.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

METHODS = {"model_windows_gpu3": 0.247, "peakatom_C": 0.283, "peakatom_v2": 0.282,
           "peakatom_D": 0.288, "peakatom_E": 0.290}  # fmt: skip
SIGMA = 0.035


def rr_matrix() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = {}
    feats = None
    for m in METHODS:
        w = pd.read_parquet(f"artifacts/cmp/{m}.parquet",
                            columns=["qid", "ik14", "formula", "is_answer", "sim", "split"])  # noqa: E501
        w = w.drop_duplicates(["qid", "ik14"])
        r = {}
        for q, g in w.groupby("qid"):
            s, a = g.sim.to_numpy(float), g.is_answer.to_numpy()
            if a.any():
                rk = 1 + int((s[~a] >= s[a].max()).sum())
                r[q] = 1 / rk if rk <= 25 else 0.0
            else:
                r[q] = 0.0
        cols[m] = pd.Series(r)
        if feats is None:
            fa = w[w.is_answer].groupby("qid").formula.first()
            feats = pd.DataFrame({"split": w.groupby("qid").split.first(),
                                  "window": w.groupby("qid").size(),
                                  "isomers": w.assign(f=w.qid.map(fa))
                                  .query("formula == f").groupby("qid").size()})  # fmt: skip
    R = pd.DataFrame(cols).fillna(0.0)
    ans = pd.read_csv("artifacts/np_h/answers.csv").set_index("molecule_id")
    t = pd.read_parquet("artifacts/np_h/test.parquet",
                        columns=["molecule_id", "ionization_mode", "precursor_mz"])  # fmt: skip
    feats["negative"] = t.groupby("molecule_id").ionization_mode.apply(
        lambda x: (x.astype(str) == "negative").any())  # fmt: skip
    feats["mz"] = t.groupby("molecule_id").precursor_mz.first()
    feats["n_spectra"] = ans.n_spectra
    return R, feats.loc[R.index]


def fit(R: np.ndarray, lb: np.ndarray, lam: float, zero: bool) -> np.ndarray:
    if zero:
        R = np.vstack([R, np.zeros((1, R.shape[1]))])
    Rt, lbt = torch.tensor(R), torch.tensor(lb)
    th = torch.zeros(len(R), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th], max_iter=500, line_search_fn="strong_wolfe")
    n = len(R)

    def loss():
        opt.zero_grad()
        w = torch.softmax(th, 0)
        chi = (((w @ Rt) - lbt) / SIGMA) ** 2
        kl = (w * torch.log(w * n + 1e-300)).sum()
        val = chi.sum() + lam * kl
        val.backward()
        return val

    opt.step(loss)
    return torch.softmax(th, 0).detach().numpy()


def main() -> None:
    R, f = rr_matrix()
    lb = np.array(list(METHODS.values()))
    X = R.to_numpy()
    print(f"{len(R)} queries x {len(METHODS)} methods; MRR@25 (higher better)")
    for zero in (False, True):
        for lam in (1.0, 10.0):
            w = fit(X, lb, lam, zero)
            wq = w[: len(X)]
            fitted = wq @ X
            loo = []
            for j in range(len(lb)):
                keep = [k for k in range(len(lb)) if k != j]
                wj = fit(X[:, keep], lb[keep], lam, zero)[: len(X)]
                loo.append(wj @ X[:, j])
            ess = 1 / np.sum((wq / wq.sum()) ** 2)
            tag = f"lam {lam}" + (", + zero cell" if zero else "")
            print(f"\n== {tag}: zero-cell weight {w[-1] if zero else 0:.2f}, effective queries "
                  f"{ess:.0f} of {len(X)}")  # fmt: skip
            t = pd.DataFrame({"LB": lb, "uniform": X.mean(0), "fitted": fitted,
                              "leave-one-out": loo}, index=list(METHODS))  # fmt: skip
            print(t.round(3).to_string())
            ww = wq / wq.sum()
            desc = {}
            for c in ("negative", "n_spectra", "mz", "window", "isomers"):
                v = f[c].astype(float).to_numpy()
                desc[c] = (np.nanmean(v), float(np.nansum(ww * v) / ww[np.isfinite(v)].sum()))
            desc["nplib share"] = ((f.split == "nplib_holdout").mean(),
                                   float(ww[(f.split == "nplib_holdout").to_numpy()].sum()))  # noqa: E501
            desc["mean rr (all methods)"] = (X.mean(), float(ww @ X.mean(1)))
            print(pd.DataFrame(desc, index=["uniform", "weighted"]).T.round(3).to_string())


if __name__ == "__main__":
    main()

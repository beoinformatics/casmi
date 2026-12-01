"""Library evidence as a calibrated likelihood ratio (user principle, 2026-11-28).

"Spectra or no spectra should not change ranking; spectra allow just narrower probability
distributions." So a candidate's library match enters as log LR(s) = log p(s | answer) / p(s | wrong
candidate), and a candidate without references gets log LR 0 (neutral by construction; a poor match
against references counts against). s = L (mean over query spectra of the best same-mode cosine)
and,
for negative spectra, x (best of cosine / shifted cosine against positive references, the 028d
quantity). Densities are binned histograms (0.05 wide, add-one smoothing), CROSS-FITTED: fitted on
np_holdout, applied to nplib_holdout and vice versa. Answer density from c1 answers with
references; wrong density from all wrong window candidates with references.

score = final + w * std(final) * (log LR_lib + log LR_x); hits >= 0.7 keep their slots.
Conditions c1 (answer's references kept) / c2-sim (removed, the answer has only model evidence).
Mix: under the principle the answer has references as often as a window candidate does (base rate
p_ref); also shown at the LB's ~15 % class-1 share (probe A, 16 Nov).

Metrics: answer's final rank, MRR@25 (higher better).

    python scripts/lib_lr_eval.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from unified_lib_eval import final_rank, lib_scores  # noqa: E402

BINS = np.linspace(-0.05, 1.0001, 22)
WEIGHTS = (0.1, 0.25, 0.5, 1.0)


def log_lr(true: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    ht = np.histogram(np.clip(true, 0, 1), BINS)[0] + 1.0
    hw = np.histogram(np.clip(wrong, 0, 1), BINS)[0] + 1.0
    return np.log(ht / ht.sum()) - np.log(hw / hw.sum())


def apply(table: np.ndarray, s: np.ndarray) -> np.ndarray:
    i = np.clip(np.digitize(np.clip(s, 0, 1), BINS) - 1, 0, len(table) - 1)
    return np.where(np.isfinite(s), table[i], 0.0)


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w.merge(lib_scores(), on=["qid", "ik14"], how="left")
    x = pd.read_parquet("artifacts/cache/xpol_window_cands.parquet")[["qid", "ik14", "x_cos"]]
    w = w.merge(x, on=["qid", "ik14"], how="left")
    w = w[w.qid.isin(set(w[w.is_answer].qid))].reset_index(drop=True)
    p_ref = w.loc[~w.is_answer, "L"].notna().mean()
    print(f"{w.qid.nunique()} queries; wrong window candidates with references: {p_ref:.1%}")

    w["llr_lib"], w["llr_x"] = 0.0, 0.0
    for split in w.split.unique():
        fit, tgt = w.split != split, w.split == split
        for col, out in (("L", "llr_lib"), ("x_cos", "llr_x")):
            t = log_lr(w.loc[fit & w.is_answer, col].dropna().to_numpy(),
                       w.loc[fit & ~w.is_answer, col].dropna().to_numpy())  # fmt: skip
            w.loc[tgt, out] = apply(t, w.loc[tgt, col].to_numpy(float))
            if split == "nplib_holdout":
                print(f"log LR {col} (fit on np_holdout), bins of 0.05 from 0:",
                      np.round(t[1:], 1).tolist())  # fmt: skip

    rows = []
    for cond in ("c1", "c2-sim"):
        for _q, g in w.groupby("qid"):
            ans = g.is_answer.to_numpy()
            ik, f = g.ik14.to_numpy(), g.final.to_numpy(float)
            L, ll, lx = g.L.to_numpy(float).copy(), g.llr_lib.to_numpy().copy(), g.llr_x.to_numpy().copy()  # noqa: E501
            if cond == "c2-sim":
                L[ans], ll[ans], lx[ans] = np.nan, 0.0, 0.0
            s = f.std() if f.std() > 0 else 1.0
            var = [("today", 0.0, 0 * f)]
            terms = (("LR lib", ll), ("LR xpol", lx), ("LR lib + xpol", ll + lx))
            var += [(name, wt, u) for name, u in terms for wt in WEIGHTS]
            for v, wt, u in var:
                rk = final_rank(ik, f + wt * s * u, L, ans)
                rows.append({"cond": cond, "split": g.split.iloc[0], "v": f"{v} w{wt}",
                             "mrr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
    r = pd.DataFrame(rows)
    t = r.pivot_table(index="v", columns=["cond", "split"], values="mrr", aggfunc="mean",
                      sort=False)  # fmt: skip
    for name, p in ((f"mix p_ref {p_ref:.2f}", p_ref), ("mix LB 0.15", 0.15)):
        for sp in ("np_holdout", "nplib_holdout"):
            t[(name, sp)] = p * t[("c1", sp)] + (1 - p) * t[("c2-sim", sp)]
    print("\nanswer's final rank, MRR@25 (higher better); mix = p x c1 + (1 - p) x c2-sim")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

"""Can weak pairwise evidence add up? (10 Dec, user: combine single-peak evidence across models)

Per pair (truth vs Tally-L4's top rival, build/frag_indistinguishable_p0.parquet) features:
window-z score differences of Dcut (sim1), Dcut-phys (sim2), two-tower (sim_tt), Learned Physics
(phys), formula-word (fw), Tally-L4; Learned Physics per-peak votes (count and intensity margins,
all peaks, energy unknown); bond-cost explanation scores (scripts/pairwise_cost_test.py, depth 3).
A symmetric L2 logistic model (no intercept; each pair as +x / -x) is fitted with 10-fold CV by
query; reported: share of pairs where the out-of-fold model prefers the truth, per group.

    python scripts/pairwise_combine_test.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from scipy.optimize import minimize

sys.path.insert(0, "scripts")
from casmi.bondtable import energy_per_dof  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.learned_physics import curve_spectrum  # noqa: E402
from casmi.models.fragapp import load_curve_net  # noqa: E402
from casmi.physics import PhysicsScorer  # noqa: E402

RDLogger.DisableLog("rdApp.*")
P1 = "artifacts/models/physics_v1"
LP_CACHE = "build/pairwise_lp_votes.parquet"


def lp_votes(d):
    if os.path.exists(LP_CACHE):
        return pd.read_parquet(LP_CACHE).set_index("qid")
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", sorted(set(d.truth) | set(d.rival)))]).to_pandas().itertuples(index=False))  # fmt: skip
    sc = PhysicsScorer(f"{P1}/bond_barriers", f"{P1}/bond_table_x.parquet", variants=f"{P1}/variants.json")
    net = load_curve_net("artifacts/models/learned_physics_w256/model.pt")
    lib = SpectralLibrary("artifacts/library")
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")

    def pred_at(s, mz, pmz, sign):
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() > 60:
            return None
        t = sc.table(s)
        if t is None:
            return None
        zmz, zwt = curve_spectrum(net, s, t, sign, pmz, energy_per_dof(np.nan, pmz, t.n_all))
        o = np.argsort(zmz)
        zmz, zwt = zmz[o], zwt[o]
        tol = np.maximum(mz * 20e-6, 0.003)
        lo, hi = np.searchsorted(zmz, mz - tol), np.searchsorted(zmz, mz + tol, side="right")
        c = np.concatenate([[0], np.cumsum(zwt)])
        return c[hi] - c[lo]

    rows = []
    for r in d.itertuples():
        vt = vr = wt = wr = 0.0
        for row, ad in zip(qr.rows[r.qid], qr.adducts[r.qid], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(mz) < 3:
                continue
            sign = 1.0 if str(ad).endswith("+") else -1.0
            pt, pr = pred_at(smi.get(r.truth, ""), mz, pmz, sign), pred_at(smi.get(r.rival, ""), mz, pmz, sign)
            if pt is None or pr is None:
                continue
            dd = pt - pr
            w = it / it.sum()
            vt += (dd > 1e-9).sum()
            vr += (dd < -1e-9).sum()
            wt += (w * (dd > 1e-9)).sum()
            wr += (w * (dd < -1e-9)).sum()
        rows.append({"qid": r.qid, "lp_vote_count": (vt - vr) / max(vt + vr, 1), "lp_vote_int": wt - wr})
    out = pd.DataFrame(rows)
    out.to_parquet(LP_CACHE)
    return out.set_index("qid")


def fit_logistic(X, y, lam=1.0):
    def f(b):
        z = X @ b
        return np.logaddexp(0, -z * (2 * y - 1)).sum() + 0.5 * lam * (b @ b)

    def g(b):
        z = X @ b
        s = 1 / (1 + np.exp(z * (2 * y - 1)))
        return -(X * ((2 * y - 1) * s)[:, None]).sum(0) + lam * b

    return minimize(f, np.zeros(X.shape[1]), jac=g, method="L-BFGS-B").x


def main() -> None:
    t0 = time.time()
    d = pd.read_parquet("build/frag_indistinguishable_p0.parquet")
    d["group"] = np.where(~d.lost, "Tally wins", np.where((d.truth_only <= 0.02) & (d.rival_only <= 0.02),
                          "mutual tie", np.where(d.truth_only <= 0.02, "rival-unique", "fixable")))  # fmt: skip
    lp = lp_votes(d)
    print(f"LP votes ready ({(time.time() - t0) / 60:.1f} min)", flush=True)
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet",
                        columns=["qid", "ik14", "sim1", "sim2", "phys", "fw", "sim_tt"]).drop_duplicates(["qid", "ik14"])  # fmt: skip
    for col in ["sim1", "sim2", "phys", "fw", "sim_tt"]:
        g = w.groupby("qid")[col]
        w[col] = (w[col] - g.transform("mean")) / g.transform("std").replace(0, 1)
    w = w.set_index(["qid", "ik14"])
    t = pd.read_parquet("artifacts/models/sheetnet_tl4/model_gate4000_scores.parquet").drop_duplicates(["qid", "ik14"])
    g = t.groupby("qid").sheet
    t["tz"] = (t.sheet - g.transform("mean")) / g.transform("std").replace(0, 1)
    t = t.set_index(["qid", "ik14"]).tz
    bc = pd.read_parquet("build/pairwise_cost_d3.parquet").set_index("qid")
    rows = []
    for r in d.itertuples():
        f = {}
        for col in ["sim1", "sim2", "phys", "fw", "sim_tt"]:
            f[col] = w[col].get((r.qid, r.truth), np.nan) - w[col].get((r.qid, r.rival), np.nan)
        f["tally"] = t.get((r.qid, r.truth), np.nan) - t.get((r.qid, r.rival), np.nan)
        f["lp_vote_count"] = lp.lp_vote_count.get(r.qid, np.nan)
        f["lp_vote_int"] = lp.lp_vote_int.get(r.qid, np.nan)
        f["cost_int"] = bc.score_int.get(r.qid, np.nan)
        f["cost_count"] = bc.score_count.get(r.qid, np.nan)
        rows.append({"qid": r.qid, "group": r.group, **f})
    X0 = pd.DataFrame(rows)
    feats = ["sim1", "sim2", "phys", "fw", "sim_tt", "tally", "lp_vote_count", "lp_vote_int", "cost_int", "cost_count"]
    Xr = X0[feats].fillna(0).to_numpy()
    Xr = Xr / (Xr.std(0) + 1e-9)
    folds = np.random.default_rng(0).permutation(len(Xr)) % 10
    res = {}
    # Tally is excluded: the rival IS Tally's top-scoring rival, so its score difference encodes the
    # pair construction (a model learns "Tally's favourite is the rival")
    for name, cols in (("A production-like: Dcut, Dcut-phys, two-tower, LP, FW", feats[:5]),
                       ("B A + LP per-peak votes", feats[:5] + feats[6:8]),
                       ("C A + bond-cost explanations", feats[:5] + feats[8:]),
                       ("D A + LP votes + bond costs", feats[:5] + feats[6:]),
                       ("E per-peak evidence only (LP votes + bond costs)", feats[6:])):  # fmt: skip
        idx = [feats.index(c) for c in cols]
        pred = np.zeros(len(Xr), bool)
        for k in range(10):
            tr, te = folds != k, folds == k
            Xt = np.vstack([Xr[tr][:, idx], -Xr[tr][:, idx]])
            yt = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
            b = fit_logistic(Xt, yt)
            pred[te] = Xr[te][:, idx] @ b > 0
        X0["p"] = pred
        res[name] = X0.groupby("group").p.mean()
    T = pd.DataFrame(res).T * 100
    print("\n10-fold CV by query; share of pairs where the combined model prefers the TRUTH (50 % = coin flip):")
    print(T.round(0)[["Tally wins", "fixable", "mutual tie", "rival-unique"]].to_string())
    print("n per group:", X0.group.value_counts().to_dict())
    nt = [i for i, f in enumerate(feats) if f != "tally"]
    b = fit_logistic(np.vstack([Xr[:, nt], -Xr[:, nt]]), np.r_[np.ones(len(Xr)), np.zeros(len(Xr))])
    print("\nfull-data weights, model D (standardised):", {feats[i]: round(float(v), 2) for i, v in zip(nt, b, strict=True)})
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

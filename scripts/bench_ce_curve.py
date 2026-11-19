"""Breakdown-curve agreement: does a candidate predict how each fragment's intensity changes with
collision energy (user idea, 2026-11-19)?

For a molecule measured at several energies (one adduct group), every predicted depth-1 fragment
of the candidate (casmi.models.ffm: proton x cleavage factors, energy-conditioned) has a predicted
intensity per energy, and the observed spectra give the matched peak's intensity per energy. The
score is the intensity-weighted concordance of the two curves: over energy pairs, +1 when
predicted and observed change in the same direction, -1 when opposite. Only the direction within
one fragment across energies is used, so errors in absolute intensity cancel.

Bench (prior-free): within-formula MRR on the windows of a diag run (scripts/model_gate.py),
score alone and z-combined with the model score, on the queries where the score is defined.

    python scripts/bench_ce_curve.py --windows artifacts/cmp/model_windows.parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import chem, splits  # noqa: E402
from casmi.candidates.learned import ce_instrument_columns  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.formula import M_H, M_PROTON  # noqa: E402
from casmi.models.ffm import FactorisedForward  # noqa: E402
from casmi.models.proton import CleavageProbScorer, ProtonScorer  # noqa: E402


def energy_group(adducts, ces):
    """Indices of the adduct group with the most distinct (rounded) energies, one spectrum per
    energy (the first), sorted by energy; [] if fewer than 2 distinct energies."""
    best: list = []
    for a in set(adducts):
        idx = [i for i, x in enumerate(adducts) if x == a and ces[i] is not None and ces[i] >= 0]
        by_ce: dict = {}
        for i in idx:
            by_ce.setdefault(round(float(ces[i])), i)
        if len(by_ce) > len(best):
            best = [by_ce[c] for c in sorted(by_ce)]
    return best if len(best) >= 2 else []


def match(um, mz, it, sign, ppm=15.0, min_da=0.003):
    out = np.zeros(len(um))
    for i, m0 in enumerate(um):
        b = 0.0
        for h in range(-2, 3):
            t = m0 + sign * M_PROTON + h * M_H
            tol = max(t * ppm * 1e-6, min_da)
            j, k = np.searchsorted(mz, t - tol), np.searchsorted(mz, t + tol, side="right")
            if k > j:
                b = max(b, float(it[j:k].max()))
        out[i] = b
    return out


def curve_score(ffm, smiles, spectra, prec, adducts, ces, min_obs=0.01, min_pred=0.02):
    g = energy_group(adducts, ces)
    if not g:
        return np.nan
    try:
        pos = chem.parse_adduct(adducts[g[0]]).charge > 0
    except ValueError:
        pos = True
    mode, sign = ("positive", 1.0) if pos else ("negative", -1.0)
    preds = [ffm.predict(smiles, mode, float(ces[i])) for i in g]
    if len(preds[0][0]) == 0:
        return np.nan
    key = np.round(preds[0][0] * 100).astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    pred_m = np.zeros((len(uniq), len(g)))
    obs_m = np.zeros((len(uniq), len(g)))
    for j, (i, (_m, w)) in enumerate(zip(g, preds, strict=True)):
        np.add.at(pred_m[:, j], inv, w)
        mz, it = (np.asarray(x, float) for x in spectra[i])
        keep = mz < prec[i] - 0.5
        mz, it = mz[keep], it[keep]
        if it.sum() <= 0:
            continue
        obs_m[:, j] = match(uniq / 100.0, mz, it / it.sum(), sign)
    pred_m = pred_m / np.maximum(pred_m.sum(0, keepdims=True), 1e-12)
    use = (obs_m.max(1) >= min_obs) & (pred_m.max(1) >= min_pred * pred_m.max())
    if not use.any():
        return np.nan
    pred_m, obs_m = pred_m[use], obs_m[use]
    conc = []
    for r in range(len(pred_m)):
        s = []
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                do, dp = obs_m[r, b] - obs_m[r, a], pred_m[r, b] - pred_m[r, a]
                if abs(do) < 0.005 or dp == 0:
                    continue
                s.append(np.sign(do) * np.sign(dp))
        conc.append(np.mean(s) if s else np.nan)
    conc = np.array(conc)
    w = obs_m.mean(1)
    ok = np.isfinite(conc)
    if not ok.any():
        return np.nan
    return float((conc[ok] * w[ok]).sum() / w[ok].sum())


def zs(x):
    x = np.asarray(x, float)
    s = np.nanstd(x)
    return (x - np.nanmean(x)) / s if s > 1e-9 else np.zeros_like(x)


def rr(score, is_ans):
    s = score[is_ans].max()
    return 1.0 / (1 + int((score > s).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="artifacts/cmp/model_windows.parquet")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--proton-model", default="artifacts/models/proton_v1")
    ap.add_argument("--cleave-model", default="artifacts/models/cleave_v1")
    ap.add_argument("--out", default="artifacts/cmp/ce_curve.parquet")
    ap.add_argument("--max-group", type=int, default=60, help="skip larger formula groups")
    args = ap.parse_args()
    t0 = time.time()
    w = pd.read_parquet(
        args.windows, columns=["qid", "split", "ik14", "formula", "sim", "is_answer"]
    )
    # same-formula groups of the answer only
    ans_f = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(ans_f)]
    db = pq.read_table(args.db, columns=["ik14", "smiles"]).to_pandas()
    smi = db[db.ik14.isin(set(w.ik14))].drop_duplicates("ik14").set_index("ik14").smiles
    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    assign = pd.read_parquet("artifacts/splits/row_assign.parquet")
    struct = pd.read_parquet("artifacts/splits/structures.parquet")
    qs = {q.qid: q for q in build_queries(rows, assign, struct) if q.qid in set(w.qid)}
    lib = SpectralLibrary("artifacts/library")
    ce, _inst = ce_instrument_columns("data/raw/train.parquet")
    ffm = FactorisedForward(ProtonScorer(args.proton_model), CleavageProbScorer(args.cleave_model))
    print(
        f"{len(qs)} queries, {len(w)} same-formula candidates; loaded {time.time() - t0:.0f}s",
        flush=True,
    )
    out = []
    for n, (qid, g) in enumerate(w.groupby("qid"), 1):
        q = qs.get(qid)
        if q is None or len(g) > args.max_group:
            continue
        spectra = [lib.spectrum(r) for r in q.rows]
        ces = [float(c) if np.isfinite(c) else -1.0 for c in ce[q.rows]]
        sc = [
            curve_score(ffm, smi.get(k), spectra, q.precursor_mz, q.adducts, ces)
            if isinstance(smi.get(k), str)
            else np.nan
            for k in g.ik14
        ]
        out.append(g.assign(ce_curve=sc))
        if n % 25 == 0:
            print(f"  {n} queries, {time.time() - t0:.0f}s", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_parquet(args.out, index=False)
    res = []
    for (sp, qid), g in d.groupby(["split", "qid"]):
        if not g.is_answer.any() or g.ce_curve.isna().all():
            continue
        a = g.is_answer.to_numpy()
        sim, cc = g.sim.to_numpy(), np.nan_to_num(g.ce_curve.to_numpy(), nan=np.nanmean(g.ce_curve))
        r = {"split": sp, "qid": qid, "n": len(g), "sim": rr(sim, a), "ce": rr(cc, a)}
        for wt in (0.25, 0.5, 1.0):
            r[f"sim+{wt}ce"] = rr(zs(sim) + wt * zs(cc), a)
        res.append(r)
    r = pd.DataFrame(res)
    print(f"done in {time.time() - t0:.0f}s; queries with a defined curve score:")
    print(r.groupby("split")[[c for c in r.columns if c not in ("split", "qid")]].mean().round(3))
    print(r.groupby("split").size().rename("n_queries"))


if __name__ == "__main__":
    main()

"""Ceiling of the reduced problem (user, 2026-11-24): formula given, rank the isomers by the
query's top-k peaks against each isomer's *measured* spectra, a stand-in for perfect spectrum
prediction. Only isomers with a library spectrum of the same polarity and precursor (adduct)
take part; the truth's reference spectra exclude the query spectra themselves (same peaks, or
cosine > 0.995 to a query spectrum, for every candidate alike). Per query spectrum each
candidate uses its one reference with the closest collision energy, so a candidate with many
spectra gets no extra tries.

Scores per query spectrum, top k measured peaks (q renormalised over them), p = the reference's
intensity share within tolerance of each peak:
  pos  sum q log max(p, 1e-3)              (positions, sizes as shares of the whole spectrum)
  rel  p renormalised over the k peaks too  (relative sizes only)
For comparison, Learned Physics w256 (gate pairs) on the same restricted candidate sets.

    python scripts/topk_ceiling.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.io import low_precision  # noqa: E402
from casmi.physics import DA, LOW, PPM  # noqa: E402

EPS = 1e-3
R = int(__import__("os").environ.get("D3C_R", "0"))
DRAWS = 5
NOISE = __import__("os").environ.get("D3C_NOISE", "")
rng = np.random.default_rng(0)
COS_GUARD = bool(int(__import__("os").environ.get("D3C_COS", "0")))
K = [1, 2, 3, 5, 10, 1000]


def shares_at(qmz, rmz, rit, prec):
    """Reference intensity share within tolerance of each query peak (intensities are sqrt)."""
    ok = (rmz >= LOW) & (rmz < prec - 0.5)
    rmz, w = rmz[ok], rit[ok] ** 2
    if NOISE == "shuffle":  # positions kept, sizes permuted among the reference's peaks
        w = rng.permutation(w)
    elif NOISE:  # positions kept, sizes multiplied by log-normal noise
        w = w * np.exp(rng.normal(0, float(NOISE), len(w)))
    if w.sum() <= 0:
        return np.zeros(len(qmz))
    o = np.argsort(rmz)
    rmz, cw = rmz[o], np.concatenate([[0.0], np.cumsum(w[o] / w.sum())])
    tol = np.maximum(qmz * PPM * 1e-6, DA) + 0.005
    return cw[np.searchsorted(rmz, qmz + tol, side="right")] - cw[np.searchsorted(rmz, qmz - tol)]


def cos(amz, ait, bmz, bit):
    global NOISE
    keep, NOISE = NOISE, ""
    p = shares_at(amz, bmz, bit, 1e9)
    NOISE = keep
    a = ait**2 / (ait**2).sum()
    return float((np.sqrt(a) * np.sqrt(p)).sum())


def topk_scores(q, p):
    out = {}
    order = np.argsort(-q)
    for k in K:
        i = order[:k]
        qq = q[i] / q[i].sum()
        out[("pos", k)] = float((qq * np.log(np.maximum(p[i], EPS))).sum())
        pr = p[i] / p[i].sum() if p[i].sum() > 0 else np.full(len(i), 1 / len(i))
        out[("rel", k)] = float((qq * np.log(np.maximum(pr, EPS))).sum())
        out[("pres", k)] = float((qq * (p[i] >= EPS)).sum())  # positions only: is there an ion?
    return out


def rr(sc: dict, truth: str) -> float:
    t = sc[truth]
    gt = sum(v > t + 1e-12 for k, v in sc.items() if k != truth)
    eq = sum(abs(v - t) <= 1e-12 for k, v in sc.items() if k != truth)
    return float(np.mean(1 / np.arange(gt + 1, gt + eq + 2)))


def main():
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    ans = pd.read_parquet("artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"])
    gate = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "skipped", "curve_ll"])
    gate = gate[~gate.skipped.astype(bool)].set_index(["qid", "ik14"]).curve_ll
    lib = SpectralLibrary("artifacts/library")
    meta = lib.meta
    lib_ce = pd.read_parquet("artifacts/ce_inst_cache.parquet", columns=["ce"]).ce.to_numpy()
    rows_of = meta.groupby("ik14").indices
    pol_arr = meta.ionization_mode.to_numpy()
    prec_arr = meta.precursor_mz.to_numpy()
    rows, dropped = [], [0, 0]
    for qid, q in ans.groupby("qid"):
        if not q.is_answer.any():
            continue
        truth = q[q.is_answer].ik14.iloc[0]
        spectra = [s for s in Q[qid][0] if len(s[0]) and not low_precision(s[0])]
        if not spectra:
            continue
        refs = {}  # ik -> list of (mz, it, ce) usable for this query's polarity/precursor
        sign, prec0 = spectra[0][3], spectra[0][2]
        pol = "positive" if sign > 0 else "negative"
        for ik in q.ik14:
            out = []
            for r in rows_of.get(ik, []):
                if pol_arr[r] != pol or abs(prec_arr[r] - prec0) > 0.02:
                    continue
                m_, i_ = lib.spectrum(int(r))
                m_, i_ = np.asarray(m_, float), np.asarray(i_, float)
                if low_precision(m_) or len(m_) < 3:
                    continue
                # the query spectra themselves are in the library under the truth: drop exact
                # copies (and, with D3C_COS, the truth's near-copies). Isomers keep everything:
                # an isomer spectrum that looks like the query is a real competitor
                dup = ik == truth and any(
                    (len(m_) == len(s[0]) and np.allclose(m_, s[0], atol=1e-4))
                    or (COS_GUARD and cos(np.asarray(s[0], float), np.asarray(s[1], float), m_, i_) > 0.995)
                    for s in spectra
                )
                dropped[ik == truth] += dup
                if not dup:
                    out.append((m_, i_, float(lib_ce[r]) if r < len(lib_ce) else -1.0))
            if out:
                refs[ik] = out
        if truth not in refs or len(refs) < 2:
            continue
        sc: dict = {ik: {} for ik in refs}
        for mz, it, prec, _sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            ok = (mz >= LOW) & (mz < prec - 0.5) & (it > 0)
            qmz, qv = mz[ok], it[ok] ** 2
            if not len(qmz):
                continue
            qv = qv / qv.sum()
            for ik, rs in refs.items():
                if R == 0:  # the one reference with the closest collision energy
                    e = np.array([r[2] for r in rs])
                    picks = [[int(np.argmin(np.where(e > 0, np.abs(e - (ce if ce and ce > 0 else 30)), 1e6)))]]
                else:  # best of R random references (same number of tries for every candidate)
                    picks = [rng.choice(len(rs), min(R, len(rs)), replace=False) for _ in range(DRAWS)]
                per_draw = []
                for pk in picks:
                    best: dict = {}
                    for j in pk:
                        for key, v in topk_scores(qv, shares_at(qmz, rs[j][0], rs[j][1], prec)).items():
                            best[key] = max(best.get(key, -np.inf), v)
                    per_draw.append(best)
                for key in per_draw[0]:
                    sc[ik].setdefault(key, []).append(float(np.mean([d[key] for d in per_draw])))
        rec = {"qid": qid, "split": q.split.iloc[0], "n": len(refs)}
        for key in sc[truth]:
            rec[f"{key[0]}{key[1]}"] = rr({ik: np.mean(s[key]) for ik, s in sc.items()}, truth)
        lp = {ik: gate.get((qid, ik), np.nan) for ik in refs}
        if all(np.isfinite(v) for v in lp.values()):
            rec["LP_all"] = rr(lp, truth)
        rr_rand = np.mean(1 / np.arange(1, len(refs) + 1))
        rec["random"] = rr_rand
        rows.append(rec)
    x = pd.DataFrame(rows)
    print(f"{len(x)} queries with the truth and >= 1 isomer in the library (median {x.n.median():.0f} "
          f"candidates); duplicates of query spectra dropped: truth {dropped[1]}, isomers {dropped[0]}")
    print("within-formula MRR (0-1, higher is better); measured reference spectra as the prediction")
    cols = ["random"] + [c for c in x.columns if c.startswith(("pos", "rel", "pres"))] + ["LP_all"]
    t = pd.concat([x[cols].mean().rename("all")] + [v[cols].mean().rename(n) for n, v in x.groupby("split")], axis=1)
    t.loc["n queries"] = [len(x)] + [len(v) for _, v in x.groupby("split")]
    print(t.round(3).to_string())
    x.to_parquet(f"build/topk_ceiling_cos{int(COS_GUARD)}_r{R}_n{NOISE or 0}.parquet")


if __name__ == "__main__":
    main()

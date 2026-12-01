"""Reference-sharpened Learned Physics (user principle, 2026-11-28).

"Spectra or no spectra should not change ranking; spectra allow just narrower probability
distributions." Every candidate is scored by the same quantity, the Learned Physics log-likelihood
of the query spectrum under the candidate's predicted spectrum. For a candidate with library spectra
the prediction is sharpened by them:
    pred = (1 - lam) * LP synthetic spectrum + lam * mean reference spectrum (intensity shares)
and lam = 0 without references. A poor reference match then counts against the candidate, a good
one for it, in the same units as the model evidence of candidates without references.

References per query spectrum: the candidate's same-mode references from the c1 026r library cache
(query rows excluded), same adduct when any, at most 8 closest in collision energy. Candidates: the
rescored set of the cached 026r c1 windows (LP finite). lam 0 must reproduce the cached LP scores.
Ranking rebuilt as fw_neg_weight_eval.py (combine_scores + sd x z(LP) + sd x z(FW)) and the final
list as unified_lib_eval.final_rank (hits >= 0.7 first). Conditions c1 / c2-sim (answer's references
removed: the answer keeps plain LP). Mix: p x c1 + (1 - p) x c2-sim at p = base rate of window
candidates with references and at the LB's ~0.15.

Metrics: answer's final rank, MRR@25 (higher better). Per-candidate scores cached to
artifacts/cache/lp_refmix.parquet (resumable; --reuse skips scoring).

    python scripts/lp_refmix_eval.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402
from unified_lib_eval import final_rank, lib_scores  # noqa: E402

from casmi.candidates.learned import ce_instrument_columns, combine_scores  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402

CACHE = Path("artifacts/cache/lp_refmix.parquet")
LAMS = (0.0, 0.25, 0.5, 0.75, 0.9)  # -1.0 (--avg): lam = n / (n + 1), synthetic = 1 of n + 1
MAX_REFS = 8
M = "artifacts/models"


def ref_share(lib, rows) -> tuple[np.ndarray, np.ndarray]:
    mzs, wts = [], []
    for r in rows:
        mz, it = lib.spectrum(int(r))
        w = np.asarray(it, float) ** 2  # stored intensities are sqrt (similarity.aligned squares)
        if w.sum() > 0:
            mzs.append(np.asarray(mz, float))
            wts.append(w / w.sum() / len(rows))
    if not mzs:
        return np.zeros(0), np.zeros(0), 0
    return np.concatenate(mzs), np.concatenate(wts) * len(rows) / len(mzs), len(mzs)


def score_candidate(lp, smiles, specs, adducts, refs):
    """-> {lam: mean log-likelihood over spectra}; refs[j] = (mz, share) or None."""
    from rdkit import Chem

    from casmi.bondtable import energy_per_dof
    from casmi.io import low_precision
    from casmi.learned_physics import curve_spectrum
    from casmi.similarity import aligned, log_likelihood

    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumAtoms() > lp.max_heavy:
        return None
    t = lp.sc.table(smiles, None)
    if t is None:
        return None
    out = {lam: [] for lam in LAMS}
    for j, (mz, it, prec, sign, ce) in enumerate(specs):
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        if not len(mz) or low_precision(mz):
            continue
        z, v = curve_spectrum(lp.net, smiles, t, sign, prec, energy_per_dof(ce, prec, t.n_all))
        v = v / v.sum() if v.sum() > 0 else v
        for lam in LAMS:
            if lam != 0 and refs[j] is not None and len(refs[j][0]):
                lm = refs[j][2] / (refs[j][2] + 1) if lam < 0 else lam  # -1: synthetic = 1 of n+1
                zz = np.concatenate([z, refs[j][0]])
                vv = np.concatenate([(1 - lm) * v, lm * refs[j][1]])
            else:
                zz, vv = z, v
            ob, pr = aligned(mz, it, zz, vv, prec)
            out[lam].append(log_likelihood(ob, pr))
    return {lam: float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
            for lam, x in out.items()}  # fmt: skip


def score_all() -> pd.DataFrame:
    from casmi.learned_physics import LearnedPhysicsScorer

    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid)) & w.phys.notna()]
    lc = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    lc = lc[lc.set_index(["qid", "ik14"]).index.isin(w.set_index(["qid", "ik14"]).index)]
    ref_keys = set(zip(lc.qid, lc.ik14, strict=True))
    w = w[[k in ref_keys for k in zip(w.qid, w.ik14, strict=True)]]
    print(f"{len(w)} rescored candidates with references in {w.qid.nunique()} queries", flush=True)
    db = pd.read_parquet("artifacts/db/candidates.parquet", columns=["ik14", "smiles"])
    smi = db[db.ik14.isin(set(w.ik14))].drop_duplicates("ik14").set_index("ik14").smiles
    qr = query_rows(set(w.qid))
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    qce = np.asarray(ce_instrument_columns("data/raw/train.parquet")[0], float)
    prec_all = lib.meta.precursor_mz.to_numpy(float)
    lp = LearnedPhysicsScorer(f"{M}/learned_physics_w256/model.pt", f"{M}/physics_v1/bond_barriers",
                              f"{M}/physics_v1/bond_table_x.parquet",
                              variants=f"{M}/physics_v1/variants.json")  # fmt: skip
    done = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["qid"])
    rows = done.to_dict("records")
    todo = [q for q in w.qid.unique() if q not in set(done.qid) and q in qr]
    for n, q in enumerate(todo):
        qrows, qad = qr[q]
        specs = []
        for r, a in zip(qrows, qad, strict=True):
            mz, it = lib.spectrum(int(r))
            ce = qce[int(r)]
            specs.append((mz, it, float(prec_all[int(r)]), 1.0 if a.endswith("+") else -1.0,
                          ce if ce > 0 else np.nan))  # fmt: skip
        lq = lc[lc.qid == q]
        for k in w[w.qid == q].ik14:
            if k not in smi.index:
                continue
            lk = lq[lq.ik14 == k]
            refs = []
            for j in range(len(specs)):
                g = lk[lk.spec == j]
                if (g.adduct == qad[j]).any():
                    g = g[g.adduct == qad[j]]
                if np.isfinite(specs[j][4]) and g.ce.notna().any():
                    g = g.assign(d=(g.ce - specs[j][4]).abs().fillna(1e9)).sort_values("d")
                g = g.drop_duplicates("lib_row").head(MAX_REFS)
                refs.append(ref_share(lib, g.lib_row.to_numpy()) if len(g) else None)
            s = score_candidate(lp, smi[k], specs, qad, refs)
            if s is not None:
                rows.append({"qid": q, "ik14": k} | {f"lam{lam}": v for lam, v in s.items()})
        if (n + 1) % 25 == 0 or n + 1 == len(todo):
            pd.DataFrame(rows).to_parquet(CACHE)
            print(f"  {n + 1} / {len(todo)} queries", flush=True)
    return pd.DataFrame(rows)


def zt(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.sum() < 2 or np.nanstd(v) == 0:
        return np.zeros(len(v))
    return np.where(ok, (v - np.nanmean(v)) / np.nanstd(v), 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--avg", action="store_true", help="equal average: lam 0 and n / (n + 1)")
    a = ap.parse_args()
    global CACHE, LAMS
    if a.avg:
        CACHE, LAMS = Path("artifacts/cache/lp_refmix_avg.parquet"), (0.0, -1.0)
    s = pd.read_parquet(CACHE) if a.reuse else score_all()
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid) & set(s.qid))]
    w = w.merge(lib_scores(), on=["qid", "ik14"], how="left")
    w = w.merge(s, on=["qid", "ik14"], how="left")
    chk = w[w["lam0.0"].notna()]
    ok = np.mean(np.abs(chk["lam0.0"] - chk.phys) < 1e-3)
    print(f"lam 0 reproduces cached LP within 1e-3 for {ok:.1%} of {len(chk)} candidates")
    p_ref = w.loc[~w.is_answer, "L"].notna().mean()
    rows = []
    for cond in ("c1", "c2-sim"):
        for _q, g in w.groupby("qid"):
            ans = g.is_answer.to_numpy()
            ik, L = g.ik14.to_numpy(), g.L.to_numpy(float).copy()
            s0 = combine_scores(g.sim1.to_numpy(float), g.sim2.to_numpy(float))
            ph, fw = g.phys.to_numpy(float), g.fw.to_numpy(float)
            top = np.flatnonzero(np.isfinite(ph) | np.isfinite(fw))
            if cond == "c2-sim":
                L[ans] = np.nan
            for lam in LAMS:
                p = ph.copy()
                mix = g[f"lam{lam}"].to_numpy(float)
                use = np.isfinite(mix) & ~(ans if cond == "c2-sim" else np.zeros(len(g), bool))
                p[use] = mix[use]
                f = s0.copy()
                if len(top) >= 2:
                    f[top] = s0[top] + s0[top].std() * zt(p[top]) + s0[top].std() * zt(fw[top])
                rk = final_rank(ik, f, L, ans)
                rows.append({"cond": cond, "split": g.split.iloc[0], "v": f"lam {lam}",
                             "mrr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
    r = pd.DataFrame(rows)
    t = r.pivot_table(index="v", columns=["cond", "split"], values="mrr", aggfunc="mean")
    for name, pp in ((f"mix p_ref {p_ref:.2f}", p_ref), ("mix LB 0.15", 0.15)):
        for sp in ("np_holdout", "nplib_holdout"):
            t[(name, sp)] = pp * t[("c1", sp)] + (1 - pp) * t[("c2-sim", sp)]
    print(f"\n{r.groupby('cond').size().iloc[0] // len(LAMS)} queries; answer's final rank, "
          "MRR@25 (higher better); lam 0 = today (026r rebuilt)")  # fmt: skip
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

"""Where does the physics score lose? Residual decomposition on the within-formula gate queries.

Per spectrum and candidate, with o_i the observed intensity shares and q_i the predicted weight
shares (casmi.physics.cosine is sum_i sqrt(o_i q_i)):

    cosine = sqrt(M) * sqrt(Q) * rho
    M    observed intensity on peaks that have a predicted ion          (1 - M: no fragment)
    Q    predicted weight that lands on an observed peak                (1 - Q: phantom ions)
    rho  agreement of the two intensity patterns on the matched peaks   (wrong weights)

1 - M is split into: found by depth-3 enumeration / a subformula of the molecule (rearrangement
or deeper) / no subformula at all. 1 - Q is split by fragment: single cut whose other half is
observed (charge on the wrong side) / single cut with neither half observed / deeper fragment;
the rest is variant weight (H shifts, isotopes, losses) of observed fragments.

Computed for the true structure and its strongest decoys (by the stored cos_vAll), so each
factor is also scored as a discriminator. Descriptive only: nothing is fitted.

  python scripts/physics_residual.py --out artifacts/cmp/physics_residual.parquet
"""

from __future__ import annotations

import argparse
import pickle
import time
from itertools import product

import numpy as np
import pandas as pd
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.bondtable import energy_per_dof
from casmi.formula import M_H, M_PROTON, parse_formula
from casmi.physics import DA, KS, LOW, PPM, PhysicsScorer, cosine, frag_table

MASS = {
    "C": 12.0,
    "H": M_H,
    "N": 14.0030740,
    "O": 15.9949146,
    "S": 31.9720707,
    "P": 30.9737615,
    "F": 18.9984032,
    "Cl": 34.9688527,
    "Br": 78.9183376,
    "I": 126.904473,
}


def matched(peaks: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """peaks that have a ref m/z within the scorer's tolerance."""
    if not len(ref):
        return np.zeros(len(peaks), bool)
    ref = np.sort(ref)
    tol = np.maximum(peaks * PPM * 1e-6, DA)
    return np.searchsorted(ref, peaks - tol) < np.searchsorted(ref, peaks + tol, side="right")


def subformula_masses(formula: str) -> np.ndarray:
    """Sorted neutral masses of all C/hetero sub-compositions (H left free)."""
    f = parse_formula(formula)
    het = [e for e in f if e not in ("C", "H") and e in MASS]
    grid = [np.arange(f[e] + 1) for e in het]
    base = np.array([sum(n * MASS[e] for n, e in zip(c, het, strict=True)) for c in product(*grid)])
    if len(base) > 20000:
        base = np.unique(np.round(base, 4))
    return np.sort((base[:, None] + 12.0 * np.arange(f.get("C", 0) + 1)[None, :]).ravel())


def is_subformula(peaks: np.ndarray, sign: float, sub: np.ndarray, n_h: int) -> np.ndarray:
    """peak = some sub-composition + h hydrogens (0 <= h <= n_h + 2) within tolerance."""
    out = np.zeros(len(peaks), bool)
    for j, p in enumerate(peaks):
        neutral = p - sign * M_PROTON
        tol = max(p * PPM * 1e-6, DA)
        lo = np.searchsorted(sub, neutral - (n_h + 2) * M_H - tol)
        hi = np.searchsorted(sub, neutral + tol, side="right")
        h = (neutral - sub[lo:hi]) / M_H
        out[j] = bool((np.abs(h - np.round(h)) * M_H <= tol).any())
    return out


def one_spectrum(sc: PhysicsScorer, t, t3, sub, n_h, smiles, spec) -> dict | None:
    mz, it, prec, sign, ce = spec
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    ok = (mz >= LOW) & (mz < prec - 0.5)
    mz, it = mz[ok], it[ok]
    if not len(mz) or it.sum() <= 0:
        return None
    x = energy_per_dof(ce, prec, t.n_all)
    w = sc.weights(t, smiles, x, sign, ce)
    smz, swt = sc.variants.sticks(t, sign, w, prec)
    cos = cosine(mz, it, smz, swt, prec)
    rng = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[rng], swt[rng]
    o = it**2 / (it**2).sum()
    hit = matched(mz, smz)
    m_share = float(o[hit].sum())
    q_share = float(swt[matched(smz, mz)].sum() / max(swt.sum(), 1e-12))
    rho = cos / np.sqrt(m_share * q_share) if m_share > 0 and q_share > 0 else 0.0
    # 1 - M: what are the peaks without a predicted ion?
    miss = ~hit
    d3 = np.zeros(len(mz), bool)
    if t3 is not None and miss.any():
        ions3 = (t3.mass[:, None] + sign * M_PROTON + KS[None, :] * M_H).ravel()
        d3 = miss & matched(mz, ions3)
    sf = np.zeros(len(mz), bool)
    rest = miss & ~d3
    if sub is not None and rest.any():
        sf[rest] = is_subformula(mz[rest], sign, sub, n_h)
    # 1 - Q: which fragments carry weight but are not observed?
    ions = t.mass[:, None] + sign * M_PROTON + KS[None, :] * M_H
    in_rng = (t.mass + sign * M_PROTON >= LOW) & (t.mass + sign * M_PROTON < prec - 0.5)
    seen = matched(ions.ravel(), mz).reshape(ions.shape).any(1)
    part = t.fr.partner[t.keep]  # index into fr (-1 none); map to the kept rows
    row_of = np.full(len(t.fr.masses), -1)
    row_of[t.keep] = np.arange(len(t.keep))
    prow = np.where(part >= 0, row_of[np.maximum(part, 0)], -1)
    pseen = np.where(prow >= 0, seen[np.maximum(prow, 0)], False)
    wr = w * in_rng
    tot = max(wr.sum(), 1e-12)
    d1 = t.depth == 1
    return {
        "cos": cos,
        "M": m_share,
        "Q": q_share,
        "rho": float(rho),
        "n_peaks": len(mz),
        "ce_known": bool(np.isfinite(x)),
        "miss_d3": float(o[d3].sum()),
        "miss_subformula": float(o[sf].sum()),
        "miss_none": float(o[miss & ~d3 & ~sf].sum()),
        "ph_wrong_side": float(wr[d1 & ~seen & pseen].sum() / tot),
        "ph_cut_unseen": float(wr[d1 & ~seen & ~pseen].sum() / tot),
        "ph_deep": float(wr[~d1 & ~seen].sum() / tot),
        "w_seen": float(wr[seen].sum() / tot),
        "w_depth1": float(wr[d1].sum() / tot),
        "n_frag": len(w),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--decoys", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/physics_residual.parquet")
    a = ap.parse_args()
    sc = PhysicsScorer(
        f"{a.phys}/bond_barriers",
        bond_table=f"{a.phys}/bond_table_x.parquet",
        variants=f"{a.phys}/variants.json",
    )
    with open(a.queries, "rb") as f:
        queries = pickle.load(f)
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer", "cos_vAll"])
    rows, t0 = [], time.time()
    qids = [q for q in w.qid.unique() if q in queries]
    for n, qid in enumerate(qids[: a.limit or None]):
        g = w[w.qid == qid]
        if not g.is_answer.any():
            continue
        smi = dict(queries[qid][1])
        dec = g[~g.is_answer].nlargest(a.decoys, "cos_vAll")
        pick = [(g[g.is_answer].ik14.iloc[0], "truth")]
        pick += [(ik, f"decoy{i + 1}") for i, ik in enumerate(dec.ik14)]
        for ik, role in pick:
            t = sc.table(smi[ik])
            if t is None:
                continue
            deep = role in ("truth", "decoy1")
            t3 = frag_table(smi[ik], 3, 30000) if deep else None
            formula = CalcMolFormula(t.mol)
            sub = subformula_masses(formula) if deep else None
            n_h = parse_formula(formula).get("H", 0)
            for k, spec in enumerate(queries[qid][0]):
                r = one_spectrum(sc, t, t3, sub, n_h, smi[ik], spec)
                if r is not None:
                    rows.append(
                        {"qid": qid, "split": g.split.iloc[0], "role": role, "spec": k}
                        | {"n_heavy": t.mol.GetNumAtoms(), "deep": deep}
                        | r
                    )
        if n % 25 == 24:
            pd.DataFrame(rows).to_parquet(a.out)
            print(f"{n + 1}/{len(qids)} queries, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(a.out)
    report(d)


def report(d: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    cols = ["cos", "M", "Q", "rho"]
    # per candidate: mean over its spectra (as the score does)
    c = d.groupby(["split", "qid", "role"]).mean(numeric_only=True).reset_index()
    print("\nmean per candidate (cos = sqrt(M) sqrt(Q) rho per spectrum)")
    print(c.groupby(["split", "role"])[cols].mean().round(3))
    t = c[c.role == "truth"]
    print("\ntruth: observed intensity without a predicted ion (1 - M), split")
    print(t.groupby("split")[["miss_d3", "miss_subformula", "miss_none"]].mean().round(3))
    print("\ntruth: predicted fragment weight by fate (shares of in-range weight)")
    ph = ["w_seen", "ph_wrong_side", "ph_cut_unseen", "ph_deep", "w_depth1"]
    print(t.groupby("split")[ph].mean().round(3))
    print("\ntruth by size")
    t = t.assign(size=pd.cut(t.n_heavy, [0, 20, 30, 40, 200]))
    print(t.groupby("size", observed=True)[cols + ["miss_none", "ph_deep"]].mean().round(3))
    print("\nshare of spectra with a known collision energy")
    print(d[d.role == "truth"].groupby("split").ce_known.mean().round(3))
    # each factor as a discriminator: truth vs its decoys, and the ceiling if a factor were fixed
    piv = c.pivot(index=["split", "qid"], columns="role", values=cols)
    dec = [r for r in c.role.unique() if r != "truth"]
    print("\ntruth beats ALL listed decoys on (share of queries)")
    out = {}
    for k in cols:
        out[k] = (piv[k]["truth"].to_numpy()[:, None] > piv[k][dec].to_numpy()).all(1)
    print(pd.DataFrame(out, index=piv.index).groupby("split").mean().round(3))
    print("\nlog-loss budget of the truth, -ln cos = -0.5 ln M - 0.5 ln Q - ln rho (medians)")
    s = d[(d.role == "truth") & (d.cos > 0)]
    b = pd.DataFrame(
        {
            "split": s.split,
            "no_fragment": -0.5 * np.log(s.M),
            "phantom": -0.5 * np.log(s.Q),
            "wrong_weights": -np.log(s.rho),
        }
    )
    print(b.groupby("split").median().round(3))
    print("\ngap truth - decoy1 per factor, in log units (mean; positive favours the truth)")
    e = 1e-3
    lg = lambda k, r: np.log(np.maximum(piv[k][r], e))  # noqa: E731
    gap = pd.DataFrame(
        {
            "M": 0.5 * (lg("M", "truth") - lg("M", "decoy1")),
            "Q": 0.5 * (lg("Q", "truth") - lg("Q", "decoy1")),
            "rho": lg("rho", "truth") - lg("rho", "decoy1"),
        }
    )
    print(gap.groupby("split").mean().round(3))


if __name__ == "__main__":
    main()

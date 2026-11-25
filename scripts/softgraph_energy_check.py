"""Does a cut-cost fragment energy prefer the true graph over DiffMS's wrong samples? (2026-11-24)

Pre-check for spectrum-guided structure generation on a soft bond-order matrix B (atoms fixed by
the formula). A peak with heavy-atom subformula F is explained by a fragment = atom subset with
membership m (sum of m over each element's atoms = F's count); its cost is the bond order cut to
release it, mT L(B) m = sum_ij B_ij (m_i - m_j)^2 / 2. Energy of a spectrum = sqrt-intensity
weighted mean over peaks of the cheapest explanation.

Two energies per candidate graph (lower = better):
  E_disc   m integer: fragments of <= 2 cleavage steps (casmi.fragment), H within +-2 of the
           subformula; a peak no fragment explains costs --miss.
  E_relax  m in [0,1]^n: a convex QP per (peak, subformula), solved by accelerated projected
           gradient. This is the energy a guided generator would see on the relaxed problem.
Also reported: the integrality gap on the truths (E_disc - E_relax), and, among the wrong samples,
Spearman(energy, Tanimoto to truth): a guidance signal should fall as samples approach the truth.

Data: the DiffMS pilot (data/external/diffms_pilot/queries.tsv,
artifacts/diffms_pilot_out/ranked.parquet: formula-correct distinct samples) and the gate's query
spectra (artifacts/cmp/count_queries.pkl: (mz, intensity, precursor_mz, sign, ce) per spectrum).
"""

from __future__ import annotations

import argparse
import itertools
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.stats import spearmanr

from casmi import chem
from casmi.formula import M_H, _ion_shifts, parse_formula
from casmi.fragment import FragmentConfig, enumerate_fragments

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------- peaks -> heavy subformulas


def subformulas(formula: str, spectra, mw: float, top: int, ppm: float):
    """Per spectrum: (weights (P,), list over peaks of [(heavy count dict as tuple, h), ...])."""
    f = parse_formula(formula)
    heavy = sorted(e for e in f if e != "H")
    hmax = f.get("H", 0)
    grids = np.array(list(itertools.product(*[range(f[e] + 1) for e in heavy])), dtype=np.int64)
    hmass = grids @ np.array([chem.element_mass(e) for e in heavy])
    out = []
    for mz, it, prec, sign, _ce in spectra:
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        keep = mz < prec - 0.5
        mz, it = mz[keep], it[keep]
        o = np.argsort(-it)[:top]
        mz, it = mz[o], it[o]
        add = chem.adduct_from_mass(prec, mw) or ("[M+H]+" if sign > 0 else "[M-H]-")
        shifts = _ion_shifts(add)
        peaks, w = [], []
        for x, y in zip(mz, it, strict=True):
            tol = max(x * ppm * 1e-6, 0.003)
            cand = set()
            for s in shifts:
                hm = x - s - hmass
                h = np.rint(hm / M_H)
                ok = (h >= 0) & (h <= hmax) & (np.abs(hm - h * M_H) <= tol) & (grids.sum(1) > 0)
                for g, hh in zip(grids[ok], h[ok], strict=True):
                    cand.add((tuple(int(v) for v in g), int(hh)))
            if cand:
                peaks.append(sorted(cand))
                w.append(np.sqrt(y))
        w = np.array(w)
        out.append((w / w.sum() if len(w) else w, peaks, heavy))
    return out


# ---------------------------------------------------------------- graph energies


def graph(mol):
    n = mol.GetNumAtoms()
    B = np.zeros((n, n))
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        B[i, j] = B[j, i] = b.GetBondTypeAsDouble()
    L = np.diag(B.sum(1)) - B
    elem = np.array([a.GetSymbol() for a in mol.GetAtoms()])
    hcount = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()])
    return B, L, elem, hcount


def project(v, groups, k):
    """Rows of v onto {m in [0,1]^n: sum over group g of m = k[:, g]} (bisection on a shift)."""
    m = np.empty_like(v)
    for gi, idx in enumerate(groups):
        x = v[:, idx]
        lo = (x.min(1) - 1)[:, None]
        hi = x.max(1)[:, None]
        tgt = k[:, gi][:, None]
        for _ in range(40):
            mid = (lo + hi) / 2
            s = np.clip(x - mid, 0, 1).sum(1, keepdims=True)
            lo = np.where(s > tgt, mid, lo)
            hi = np.where(s > tgt, hi, mid)
        m[:, idx] = np.clip(x - (lo + hi) / 2, 0, 1)
    return m


def relaxed_costs(L, elem, heavy, combos, iters):
    """min_m mT L m per heavy combo (K, n_heavy_elements): convex, FISTA."""
    groups = [np.where(elem == e)[0] for e in heavy]
    k = np.asarray(combos, float)
    n = L.shape[0]
    frac = np.zeros((len(k), n))
    for gi, idx in enumerate(groups):
        frac[:, idx] = (k[:, gi] / max(len(idx), 1))[:, None]
    rng = np.random.default_rng(0)
    m = project(frac + 0.3 * rng.standard_normal(frac.shape), groups, k)
    y, t = m.copy(), 1.0
    step = 1 / (2 * max(np.linalg.eigvalsh(L).max(), 1e-6))
    for _ in range(iters):
        m_new = project(y - step * 2 * (y @ L), groups, k)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = m_new + (t - 1) / t_new * (m_new - m)
        m, t = m_new, t_new
    return np.einsum("ki,ij,kj->k", m, L, m), m


def energies(mol, sub, a):
    B, L, elem, hcount = graph(mol)
    fr = enumerate_fragments(mol, FragmentConfig(max_depth=2))
    if fr is None:
        return np.nan, np.nan, np.nan
    heavy = sub[0][2]
    # discrete fragments indexed by heavy composition -> list of (H count, cut cost)
    by_comp: dict[tuple, list[tuple[int, float]]] = {}
    for atoms in fr.atoms:
        if len(atoms) == mol.GetNumAtoms():
            continue
        mi = np.zeros(len(elem))
        mi[list(atoms)] = 1
        comp = tuple(int((elem[list(atoms)] == e).sum()) for e in heavy)
        by_comp.setdefault(comp, []).append((int(hcount[list(atoms)].sum()), float(mi @ L @ mi)))
    combos = sorted({c for _, peaks, _ in sub for p in peaks for c, _ in p})
    if not combos:
        return np.nan, np.nan, np.nan
    rc, _ = relaxed_costs(L, elem, heavy, combos, a.iters)
    rcost = dict(zip(combos, rc, strict=True))
    Ed, Er, expl = [], [], []
    for w, peaks, _ in sub:
        if not len(w):
            continue
        d, r, x = [], [], []
        for p in peaks:
            best = a.miss
            for c, h in p:
                for hf, cut in by_comp.get(c, ()):
                    if abs(hf - h) <= 2:
                        best = min(best, cut)
            d.append(best)
            x.append(best < a.miss)
            r.append(min(rcost[c] for c, _ in p))
        Ed.append(w @ d)
        Er.append(w @ r)
        expl.append(w @ np.array(x, float))
    return float(np.mean(Ed)), float(np.mean(Er)), float(np.mean(expl))


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30, help="peaks per spectrum (by intensity)")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--miss", type=float, default=6.0, help="E_disc cost of an unexplained peak")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--out", default="artifacts/softgraph/energy_check.parquet")
    a = ap.parse_args()
    t0 = time.time()
    q = pd.read_csv("data/external/diffms_pilot/queries.tsv", sep="\t")
    s = pd.read_parquet("artifacts/diffms_pilot_out/ranked.parquet")
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    db = (
        pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                      filters=[("ik14", "in", list(q.ik14))])
        .to_pandas().drop_duplicates("ik14").set_index("ik14").smiles
    )  # fmt: skip
    if a.max_queries:
        q = q.head(a.max_queries)
    rows = []
    for i, r in enumerate(q.itertuples(), 1):
        tm = Chem.MolFromSmiles(db[r.ik14])
        tf = CalcMolFormula(tm)
        tfp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, 2048)
        mw = chem.formula_mass(tf.rstrip("+-"))
        sub = subformulas(tf, Q[r.qid][0], mw, a.top, a.ppm)
        dec = s[(s.qid == r.qid) & ~s.truth]
        cands = [(Chem.MolToSmiles(tm), True, 1.0, np.nan)] + [
            (x.smiles, False, x.tanimoto, x.P) for x in dec.itertuples()
        ]
        for smi, truth, tan, P in cands:
            m = Chem.MolFromSmiles(smi)
            Ed, Er, ex = energies(m, sub, a)
            rows.append(dict(qid=r.qid, split=r.split, unseen=r.unseen, smiles=smi, truth=truth,
                             tanimoto=tan, P=P, E_disc=Ed, E_relax=Er, explained=ex))  # fmt: skip
        print(f"{i}/{len(q)} {r.qid}: {len(cands) - 1} decoys, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    import os

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_parquet(a.out, index=False)
    report(d)
    print(f"-> {a.out}  ({time.time() - t0:.0f} s)")


def report(d: pd.DataFrame) -> None:
    d = d.copy()
    d["neg_explained"] = -d.explained
    print("\nPer energy, over queries with >= 1 decoy (lower energy = predicted truth):")
    print("  AUC = P(truth energy < random decoy energy), higher is better, 0.5 = no signal;")
    print("  rank = truth's mean rank among truth + decoys (1 best), random = mean (n+1)/2;")
    print("  rho = mean Spearman(energy, Tanimoto to truth) over decoys, NEGATIVE is good.")
    for col in ["E_disc", "E_relax", "neg_explained"]:
        auc, rk, rnd, rho = [], [], [], []
        for _, g in d.groupby("qid"):
            t, x = g[g.truth][col], g[~g.truth][col].dropna()
            if t.isna().all() or len(x) == 0:
                continue
            tv = float(t.iloc[0])
            auc.append(((x > tv).sum() + 0.5 * (x == tv).sum()) / len(x))
            rk.append(1 + (x < tv).sum() + 0.5 * (x == tv).sum())
            rnd.append((len(x) + 2) / 2)
            if len(x) >= 4 and x.nunique() > 1:
                rho.append(spearmanr(x, g[~g.truth].loc[x.index].tanimoto).statistic)
        print(f"  {col:14s} n={len(auc):2d}  AUC {np.mean(auc):.3f}  rank {np.mean(rk):5.2f} "
              f"(random {np.mean(rnd):5.2f})  rho {np.nanmean(rho):+.3f} (n={len(rho)})")  # fmt: skip
    t = d[d.truth]
    gap = t.E_disc - t.E_relax
    print(f"\nTruths: E_disc median {t.E_disc.median():.2f}, E_relax median "
          f"{t.E_relax.median():.2f}, integrality gap median {gap.median():.2f} "
          f"(p10 {gap.quantile(.1):.2f}, p90 {gap.quantile(.9):.2f}); explained share median "
          f"{t.explained.median():.2f}")  # fmt: skip


if __name__ == "__main__":
    main()

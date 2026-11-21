"""Training-free fragment-count model (meta/plan_formula_density.md, milestone 1b).

Per candidate: enumerate its fragments (casmi.fragment: connected heavy-atom pieces after
<= --depth cleavages, one bridge bond or one ring opened by a same-ring bond pair per step;
the intact molecule dropped). **One fragment, one unit:** a fragment is its heavy-atom set; its
unit is split over its ion variants, H shifts k (m/z = m_f +- m_proton + k m_H, a fixed prior)
times the isotope envelope (M, M+1, M+2 from the fragment's C / H / O / S counts, exact
arithmetic). A lost heavy atom is a different fragment (its own enumeration entry). Predicted
spectrum = sum of the units; peaks at the same mass add up (the "counts").

Scores per spectrum (peaks 50 .. precursor - 0.5; library intensities are sqrt), mean over a
query's spectra:
  share     explained intensity share, presence / absence (classic MetFrag-like reference)
  cos_*     cosine(observed, predicted) with the predicted counts sqrt-transformed like the
            observed intensities; variants: see VARIANTS
Gate: within-formula MRR on np_holdout + nplib_holdout from a diag-window parquet, next to its
two-tower (sim_tt), peak-fragment (sim_pf) and combined (sim) scores. No weights are fitted.

    python scripts/count_model.py artifacts/cmp/peakatom_D.parquet --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.bondtable import BarrierTable, BondTable, bond_rates, energy_per_dof  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.formula import M_H, M_PROTON  # noqa: E402
from casmi.fragment import FragmentConfig, enumerate_fragments, select_by_weight  # noqa: E402
from casmi.physics import X_DEFAULT as PHYS_X_DEFAULT  # noqa: E402

RDLogger.DisableLog("rdApp.*")
D13C = 1.0033548
KS = np.arange(-3, 4)  # H shifts
# H-shift priors over KS = -3..3 (k = -1: the cut piece itself, k = 0: one H gained)
H_PEAKED = np.array([0.02, 0.08, 0.35, 0.35, 0.12, 0.06, 0.02])
H_FLAT = np.array([0, 1, 1, 1, 1, 1, 0], float)
# name: (max depth, H prior, isotopes, per-depth weights)
VARIANTS = {
    "cos": (2, H_PEAKED, True, (1.0, 1.0)),
    "cos_noiso": (2, H_PEAKED, False, (1.0, 1.0)),
    "cos_flatH": (2, H_FLAT, True, (1.0, 1.0)),
    "cos_d1": (1, H_PEAKED, True, (1.0, 0.0)),
    "cos_d1x3": (2, H_PEAKED, True, (3.0, 1.0)),
}
# with --bond-table: fragment weight = prod over boundary bonds p_b ("bond"), times
# prod over internal bonds (1 - p_b) ("surv": the fragment must not break further)
BOND_VARIANTS = {
    "cos_bond": (2, H_PEAKED, True, "bond"),
    "cos_bond_d1": (1, H_PEAKED, True, "bond"),
    "cos_surv": (2, H_PEAKED, True, "surv"),
}
# with --barriers: the same, p_b at the spectrum's energy per mode (pooled table if CE unknown)
BARRIER_VARIANTS = {
    "cos_barrier": (2, H_PEAKED, True, "bond"),
    "cos_barrier_d1": (1, H_PEAKED, True, "bond"),
    "cos_barrier_surv": (2, H_PEAKED, True, "surv"),
}
# competing-channel survival: S = exp(-sum of internal rates at the fragment's energy per mode
# x_f = gamma * x); "comp" variants are boundary weight x S, "chg" multiplies 2 P(keeps charge)
GAMMAS = (0.3, 0.5, 0.7)
COMP_VARIANTS = {f"cos_comp{g}": g for g in GAMMAS}
CHARGE_VARIANTS = {"cos_chg": None, "cos_comp0.5_chg": 0.5}
X_DEFAULT = 12.8  # energy per mode used for survival when the CE is unknown (median bin)
_BT: BondTable | None = None
_BAR: BarrierTable | None = None
_PROTON = None
_VAR = None  # --variants: counted ion-variant table (scripts/build_variant_table.py)
VARIANT_SET = {"cos_vH": "H", "cos_vA": "A", "cos_vL": "L", "cos_vAll": "HAL"}
M_NA, M_K = 22.989218, 38.963158
H_PSEUDO = 50.0  # backoff pseudo-matches towards the polarity-level H-shift distribution
_HP: dict = {}
_LL = False  # --ll: also compute the likelihood scores
_GNN = None  # casmi.models.bondgnn.BondGNNScorer (--bond-gnn): p_b from the molecule's GNN
_SELECT = False  # --frag-select: cap fragments by physics weight (casmi.fragment.select_by_weight)
# with --bond-gnn: boundary-bond weights from the GNN's q_b(x) (ring bonds q_b, so a ring
# opening weighs q_i q_j); x from the spectrum's CE, X_DEFAULT if unknown
GNN_VARIANTS = {
    "cos_gnn": (2, H_PEAKED, True, "bond"),
    "cos_gnn_d1": (1, H_PEAKED, True, "bond"),
}
PPM, DA, LOW, BIN = 10.0, 0.003, 50.0, 0.005
M_CO, M_H2O = 27.994915, 18.010565
LOSS_DEF = {
    "CO": (M_CO, 1, 1),
    "2CO": (2 * M_CO, 2, 2),
    "H2O": (M_H2O, 0, 1),
    "CO+H2O": (M_CO + M_H2O, 1, 2),
}


def frag_table(smiles: str, depth: int, max_frag: int):
    """(mass, depth, nC, nH, nO, nS, w_bond, w_surv) of every fragment except the intact
    molecule, or None; the bond weights are 1 without a bond table."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    sel = _SELECT and _BAR is not None and m.GetNumBonds() > 0
    cap = 30000 if sel else max_frag  # selection pool, as casmi.physics.frag_table
    fr = enumerate_fragments(m, FragmentConfig(max_depth=depth, max_fragments=cap))
    if fr is None:
        return None
    if sel:
        fr = select_by_weight(m, fr, _BAR.bond_p(m, PHYS_X_DEFAULT), max_frag)
    sym = np.array([a.GetSymbol() for a in m.GetAtoms()])
    nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    keep = fr.depth > 0
    idx = [np.fromiter(a, int) for a, k in zip(fr.atoms, keep, strict=True) if k]
    cnt = lambda e: np.array([(sym[i] == e).sum() for i in idx])  # noqa: E731
    wb = ws = np.ones(len(idx))
    bm = im = ring = None
    if _BT is not None and m.GetNumBonds():
        inside = np.zeros((len(idx), m.GetNumAtoms()), bool)
        for r, i in enumerate(idx):
            inside[r, i] = True
        u = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()])
        v = np.array([b.GetEndAtomIdx() for b in m.GetBonds()])
        p = np.clip(_BT.bond_p(m), 1e-4, 1 - 1e-4)
        bm = (inside[:, u] ^ inside[:, v]).astype(float)
        im = (inside[:, u] & inside[:, v]).astype(float)
        ring = np.array([b.IsInRing() for b in m.GetBonds()])
        pairs = np.array(
            sorted(
                {
                    (min(a, b), max(a, b))
                    for r in m.GetRingInfo().BondRings()
                    for i, a in enumerate(r)
                    for b in r[i + 1 :]
                }
            ),
            dtype=np.int64,
        ).reshape(-1, 2)
        # pair inside the fragment = both bonds internal
        pin = (im[:, pairs[:, 0]] * im[:, pairs[:, 1]]) if len(pairs) else np.zeros((len(idx), 0))
        wb = np.exp(bm @ np.log(p))
        bl = list(m.GetBonds())
        first = np.where(bm.any(1), bm.argmax(1), -1)
        hkeys = []
        for r, bi in enumerate(first):
            if bi < 0:
                hkeys.append("")
                continue
            bd = bl[bi]
            a0 = bd.GetBeginAtomIdx()
            el = sym[a0] if inside[r, a0] else sym[bd.GetEndAtomIdx()]
            order = "a" if bd.GetIsAromatic() else str(int(bd.GetBondTypeAsDouble()))
            hkeys.append(f"{'ring' if bd.IsInRing() else 'bridge'}|{el}|{order}")
        ws = wb * np.exp((inside[:, u] & inside[:, v]) @ np.log1p(-p))
    return (
        fr.masses[keep],
        fr.depth[keep],
        cnt("C"),
        np.array([nh[i].sum() for i in idx]),
        cnt("O"),
        cnt("S"),
        wb,
        ws,
        bm,
        m,
        im,
        ring,
        pairs if bm is not None else None,
        pin if bm is not None else None,
        fr,
        keep,
        smiles,
        hkeys if bm is not None else None,
    )


def sticks(t, sign: float, hprior, iso: bool, dw):
    """Predicted ion sticks (m/z, weight) for one fragment table; each fragment sums to its
    depth weight."""
    mass, depth, nc, nh, no, ns, wb, ws = t[:8]
    if dw == "bond":
        w = wb
    elif dw == "surv":
        w = ws
    else:
        w = np.where(depth == 1, dw[0], dw[1]).astype(float)
    hp = hprior / hprior.sum()
    if iso:
        r1 = 0.0107 * nc + 0.000115 * nh + 0.00038 * no + 0.0079 * ns
        r2 = r1**2 / 2 + 0.00205 * no + 0.0442 * ns
        env = np.stack([np.ones_like(r1), r1, r2], 1)
        env /= env.sum(1, keepdims=True)
        dm = np.array([0.0, D13C, 2 * D13C])
    else:
        env, dm = np.ones((len(mass), 1)), np.zeros(1)
    mz = mass[:, None, None] + sign * M_PROTON + KS[None, :, None] * M_H + dm[None, None, :]
    wt = w[:, None, None] * hp[None, :, None] * env[:, None, :]
    ok = wt > 0
    return mz[ok], wt[ok]


def cos_score(mz, it, smz, swt, prec):
    """cosine(observed sqrt intensities, sqrt of predicted counts), both on LOW .. prec - 0.5;
    observed-side counts within tolerance, predicted norm on a BIN grid."""
    keep = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[keep], swt[keep]
    if not len(smz) or not len(mz):
        return 0.0
    o = np.argsort(smz)
    smz, cw = smz[o], np.concatenate([[0.0], np.cumsum(swt[o])])
    tol = np.maximum(mz * PPM * 1e-6, DA)
    lo, hi = np.searchsorted(smz, mz - tol), np.searchsorted(smz, mz + tol, side="right")
    at = np.sqrt(np.maximum(cw[hi] - cw[lo], 0))
    b = np.bincount(np.floor((smz - LOW) / BIN).astype(np.int64), weights=swt[o])
    norm = np.sqrt(b.sum())  # norm of the sqrt-count vector
    return float((it * at).sum() / (np.linalg.norm(it) * norm + 1e-12))


LL_EPS = (0.05, 0.2, 0.5)
LL_ALPHA = (0.5, 1.0)


def ll_scores(mz, it, smz, swt, prec) -> dict:
    """Intensity-weighted log-likelihood of the observed peaks under the candidate's predicted
    spectrum (user priority 2026-11-20: penalise both unexplained observed peaks and predicted
    peaks that are absent). Predicted counts normalised to a density over m/z (each stick spread
    over its +-tol window); every observed intensity unit comes from it with prob 1 - eps or from
    a flat background u = 1 / (prec - 0.5 - LOW) with prob eps:
        sum_p a_p log((1 - eps) d(m_p) + eps u) - log u,    a_p ∝ I_p^alpha, sum a_p = 1
    (I = raw intensity; minus log u so that "explained like background" scores 0). Returns
    {(eps, alpha): score}."""
    hi_mz = prec - 0.5
    keep = (smz >= LOW) & (smz < hi_mz)
    smz, swt = smz[keep], swt[keep]
    ok = (mz >= LOW) & (mz < hi_mz)
    mz, it = mz[ok], it[ok]
    if not len(mz) or hi_mz <= LOW:
        return {}
    u = 1.0 / (hi_mz - LOW)
    tol = np.maximum(mz * PPM * 1e-6, DA)
    if len(smz) and swt.sum() > 0:
        o = np.argsort(smz)
        sm, cw = smz[o], np.concatenate([[0.0], np.cumsum(swt[o])])
        mass = cw[np.searchsorted(sm, mz + tol, side="right")] - cw[np.searchsorted(sm, mz - tol)]
        dens = mass / swt.sum() / (2 * tol)
    else:
        dens = np.zeros(len(mz))
    raw = it**2  # library intensities are sqrt
    out = {}
    for a in LL_ALPHA:
        w = raw**a
        w = w / w.sum()
        for e in LL_EPS:
            out[(e, a)] = float((w * np.log((1 - e) * dens + e * u)).sum() - np.log(u))
    return out


def _init(bond_table, barriers="", only=None, proton="", gnn="", variants="", select=False):
    global _BT, _BAR, VARIANTS, _PROTON, _GNN, _VAR, _SELECT
    _SELECT = select
    if bond_table:
        _BT = BondTable(bond_table)
        VARIANTS = {**VARIANTS, **BOND_VARIANTS}
    if barriers:
        _BAR = BarrierTable(barriers)
        VARIANTS = {**VARIANTS, **BARRIER_VARIANTS}
    if variants:
        with open(variants) as f:
            _VAR = json.load(f)
        # share of a unit on [f + cation]+: cation matches / (cation + protonated matches)
        _VAR["cation_share"] = {
            str(round(M_NA if a == "[M+Na]+" else M_K, 3)): v["p_cation"]
            / max(v["p_cation"] + v["p_h"], 1e-9)
            for a, v in _VAR["cation"].items()
        }
    if gnn:
        import torch

        torch.set_num_threads(1)
        from casmi.models.bondgnn import BondGNNScorer

        _GNN = BondGNNScorer(gnn)
        VARIANTS = {**VARIANTS, **GNN_VARIANTS}
    if only:
        VARIANTS = {k: v for k, v in VARIANTS.items() if k in only or k in GNN_VARIANTS}
    if proton:
        import torch

        torch.set_num_threads(1)
        from casmi.models.proton import ProtonScorer

        _PROTON = ProtonScorer(proton, fp_cache=5000)


X_GRID = np.array([1.4, 2.8, 4.9, 6.9, 9.4, 12.8, 17.3, 23.2, 31.2, 42.4, 59.2, 81.5])
INFER_TOP = 5  # candidates (by the pooled-table score) that vote on a spectrum's energy


def _weights(t, p):
    """(boundary weight, boundary x survival). Survival = prod over the fragment's internal
    bridge bonds of (1 - p_b) x prod over same-ring bond pairs inside it of (1 - p_i p_j): a ring
    loses atoms only when two of its bonds break (user, 2026-11-20), and p_i p_j is exactly the
    pair's opening weight on the boundary side."""
    wb = np.exp(t[8] @ np.log(p))
    log_s = t[10] @ np.where(t[11], 0.0, np.log1p(-p))
    pairs, pin = t[12], t[13]
    if len(pairs):
        log_s = log_s + pin @ np.log1p(-p[pairs[:, 0]] * p[pairs[:, 1]])
    return wb, wb * np.exp(log_s)


def at_x(t, x: float):
    """Fragment table with boundary-bond (and survival) weights at energy per mode x."""
    p = np.clip(_BAR.bond_p(t[9], x), 1e-4, 1 - 1e-4)
    return (*t[:6], *_weights(t, p), *t[8:])


def comp_survival(t, x: float, gamma: float) -> np.ndarray:
    """exp(-sum over internal bridge bonds k_b - sum over internal same-ring pairs sqrt(k_i k_j)),
    rates at x_f = gamma x."""
    k = bond_rates(_BAR, t[9], gamma * x)
    tot = t[10] @ np.where(t[11], 0.0, k)
    pairs, pin = t[12], t[13]
    if len(pairs):
        tot = tot + pin @ np.sqrt(k[pairs[:, 0]] * k[pairs[:, 1]])
    return np.exp(-tot)


_CHG: dict = {}


def charge_weight(t, smiles: str, mode: str, ce: float) -> np.ndarray:
    """2 P(fragment keeps the charge) for both halves of every single cleavage (proton_v1), 1
    for deeper fragments; cached per (molecule, mode, CE rounded to 10 eV)."""
    ce10 = 40.0 if not np.isfinite(ce) or ce <= 0 else float(round(ce, -1))
    key = (smiles, mode, ce10)
    if key in _CHG:
        return _CHG[key]
    if len(_CHG) > 2000:
        _CHG.clear()
    fr, keep, mol = t[14], t[15], t[9]
    p = np.full(len(fr.masses), 0.5)
    pairs, orders, idx = [], [], []
    for i in range(len(fr.masses)):
        j = int(fr.partner[i])
        if fr.depth[i] != 1 or j < 0 or j < i:
            continue
        a, b = fr.atoms[i], fr.atoms[j]
        try:
            sa = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(a), canonical=True)
            sb = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(b), canonical=True)
        except Exception:
            continue
        cut = [
            bd for bd in mol.GetBonds() if (bd.GetBeginAtomIdx() in a) != (bd.GetEndAtomIdx() in a)
        ]
        orders.append(cut[0].GetBondTypeAsDouble() if len(cut) == 1 else 1.0)
        pairs.append((sa, sb))
        idx.append((i, j))
    if pairs:
        prob = _PROTON.prob(pairs, mode, orders, [ce10] * len(pairs))
        for (i, j), q in zip(idx, prob, strict=True):
            p[i], p[j] = float(q), 1.0 - float(q)
    _CHG[key] = 2.0 * p[keep]
    return _CHG[key]


def n_atoms_all(m) -> int:
    return m.GetNumAtoms() + sum(a.GetTotalNumHs() for a in m.GetAtoms())


def at_energy(t, ce: float, prec: float):
    """Fragment table with boundary-bond weights at this spectrum's energy per mode."""
    if t is None or _BAR is None or t[8] is None:
        return t
    m = t[9]
    n_all = m.GetNumAtoms() + sum(a.GetTotalNumHs() for a in m.GetAtoms())
    x = energy_per_dof(ce, prec, n_all)
    if not np.isfinite(x):
        return t
    p = np.clip(_BAR.bond_p(m, x), 1e-4, 1 - 1e-4)
    return (*t[:6], *_weights(t, p), *t[8:])


def h_prior(key: str, pos: bool) -> np.ndarray:
    """Counted H-shift distribution over KS for a cut key, backed off to the polarity level."""
    pol = "+" if pos else "-"
    full = f"{pol}|{key}"
    if full in _HP:
        return _HP[full]
    base = np.array(_VAR["hshift"].get(pol, H_PEAKED), float)
    base = base / base.sum()
    c = np.array(_VAR["hshift"].get(full, [0] * 7), float) if key else np.zeros(7)
    hp = (c + H_PSEUDO * base) / (c.sum() + H_PSEUDO)
    _HP[full] = hp
    return hp


def cation_of(prec: float, t) -> float | None:
    """Na+ / K+ adduct from precursor m/z minus the candidate's neutral mass, else None."""
    m = Descriptors.ExactMolWt(t[9])
    for cm_ in (M_NA, M_K):
        if abs(prec - m - cm_) < 0.01:
            return cm_
    return None


def sticks_var(t, sign: float, w: np.ndarray, prec: float, which: str):
    """Ion sticks with counted variants, one unit per fragment split over its variants:
    H  counted H-shift prior per cut key instead of the fixed prior
    A  Na+/K+ spectra: share of each unit on the cation-retaining ion [f + cation]+
    L  rearrangement losses (CO, 2CO, H2O, CO+H2O) of every ion at their counted rates,
       composition permitting; plus the precursor's own losses (one unit at counted rates)."""
    mass, nc, nh, no = t[0], t[2], t[3], t[4]
    pos = sign > 0
    if "H" in which:
        hp = np.stack([h_prior(k, pos) for k in t[17]])
    else:
        hp = np.broadcast_to(H_PEAKED / H_PEAKED.sum(), (len(mass), len(KS)))
    r1 = 0.0107 * nc + 0.000115 * nh + 0.00038 * no + 0.0079 * t[5]
    r2 = r1**2 / 2 + 0.00205 * no + 0.0442 * t[5]
    env = np.stack([np.ones_like(r1), r1, r2], 1)
    env /= env.sum(1, keepdims=True)
    dm = np.array([0.0, D13C, 2 * D13C])
    main = w.astype(float).copy()
    out_mz, out_w = [], []
    cat = cation_of(prec, t) if ("A" in which and pos) else None
    if cat is not None:
        share = _VAR["cation_share"][str(round(cat, 3))]
        out_mz.append((mass[:, None] + cat + dm[None, :]).ravel())
        out_w.append((w[:, None] * share * env).ravel())
        main = main * (1 - share)
    losses = []
    if "L" in which:
        for name, (lm, c, o) in LOSS_DEF.items():
            rate = _VAR["loss"].get(name, {}).get("rate", 0.0)
            ok = (nc >= c) & (no >= o)
            if rate > 0 and ok.any():
                losses.append((lm, rate * ok))
        tot = sum(r for _, r in losses) if losses else 0.0
        main = main * (1 - tot)
    base_mz = mass[:, None, None] + sign * M_PROTON + KS[None, :, None] * M_H + dm[None, None, :]
    base_w = hp[:, :, None] * env[:, None, :]
    out_mz.append(base_mz.ravel())
    out_w.append((main[:, None, None] * base_w).ravel())
    for lm, r in losses:
        out_mz.append((base_mz - lm).ravel())
        out_w.append(((w * r)[:, None, None] * base_w).ravel())
    if "L" in which:  # precursor losses: one unit at counted rates (isotope-free)
        syms = [a.GetSymbol() for a in t[9].GetAtoms()]
        mc, mo = syms.count("C"), syms.count("O")
        for name, (lm, c, o) in LOSS_DEF.items():
            pr = _VAR["precursor_loss"].get(name, {}).get("rate", 0.0)
            if pr > 0 and mc >= c and mo >= o:
                out_mz.append(np.array([prec - lm]))
                out_w.append(np.array([pr]))
    mz, wt = np.concatenate(out_mz), np.concatenate(out_w)
    ok = wt > 0
    return mz[ok], wt[ok]


def at_energy_gnn(t, ce: float, prec: float):
    """Fragment table with boundary-bond weights q_b(x) from the bond GNN."""
    if t is None or _GNN is None or t[8] is None:
        return t
    x = energy_per_dof(ce, prec, n_atoms_all(t[9]))
    x = X_DEFAULT if not np.isfinite(x) else x
    p = _GNN.bond_p(t[16], x)
    if p is None:
        return t
    p = np.clip(p, 1e-4, 1 - 1e-4)
    w = np.exp(t[8] @ np.log(p))
    return (*t[:6], w, w, *t[8:])


def _share_at(track, mz, val, tol):
    """Sum of val over peaks mz within tol of each track position (mz sorted)."""
    o = np.argsort(mz)
    mz, cw = mz[o], np.concatenate([[0.0], np.cumsum(val[o])])
    return cw[np.searchsorted(mz, track + tol, side="right")] - cw[np.searchsorted(mz, track - tol)]


def trend_score(series) -> float:
    """Breakdown-curve agreement across a CE series (same precursor = same adduct): per observed
    peak position, Pearson correlation over the spectra between its observed intensity share and
    the predicted share (barrier weights at each spectrum's energy), weighted by its mean observed
    share; mean over precursor groups with >= 2 distinct CEs. NaN without such a group."""
    groups: dict = {}
    for s in series:
        groups.setdefault(s[0], []).append(s)
    out = []
    for g in groups.values():
        if len({s[1] for s in g}) < 2:
            continue
        track = np.unique(np.round(np.concatenate([s[2] for s in g]), 2))
        tol = np.maximum(track * PPM * 1e-6, DA)
        obs, pred = [], []
        for _, _, mz, share, smz, swt, prec in g:
            keep = (smz >= LOW) & (smz < prec - 0.5)
            smz, swt = smz[keep], swt[keep]
            obs.append(_share_at(track, mz, share, tol))
            pred.append(_share_at(track, smz, swt / max(swt.sum(), 1e-12), tol))
        o, p = np.array(obs).T, np.array(pred).T  # (tracks, spectra)
        oc, pc = o - o.mean(1, keepdims=True), p - p.mean(1, keepdims=True)
        den = np.sqrt((oc**2).sum(1) * (pc**2).sum(1))
        ok = den > 1e-12
        if not ok.any():
            out.append(0.0)
            continue
        r = (oc[ok] * pc[ok]).sum(1) / den[ok]
        w = o.mean(1)
        # tracks the candidate cannot explain at all carry no trend: count them as r = 0
        out.append(float((w[ok] * r).sum() / max(w.sum(), 1e-12)))
    return float(np.mean(out)) if out else np.nan


def score_query(job):
    qid, cands, spectra, max_frag, opts = job
    infer, comp, charge = opts["infer"], opts["comp"], opts["charge"]
    rows = []
    grid = {}  # candidate index -> {spectrum index: cosine per X_GRID}
    for ik, smi in cands:
        res = {"qid": qid, "ik14": ik}
        tabs = {d: frag_table(smi, d, max_frag) for d in (1, 2)}
        if tabs[2] is None:
            rows.append(res)
            continue
        extra = [*(COMP_VARIANTS if comp else []), *(CHARGE_VARIANTS if charge else [])]
        acc = {k: [] for k in ["share", *VARIANTS, *extra]}
        series, series_s = [], []  # per spectrum, for the breakdown-curve scores
        grid[len(rows)] = {}
        for si, (mz, it, prec, sign, ce) in enumerate(spectra):
            keep = (mz >= LOW) & (mz < prec - 0.5)
            mz, it = mz[keep], it[keep]
            if not len(mz) or it.sum() <= 0:
                continue
            tx = {d: at_energy(tabs[d], ce, prec) for d in (1, 2)}
            if _VAR is not None and tx[2] is not None and tx[2][8] is not None:
                for name, which in VARIANT_SET.items():
                    smz, swt = sticks_var(tx[2], sign, tx[2][6], prec, which)
                    acc.setdefault(name, []).append(cos_score(mz, it, smz, swt, prec))
            if _BAR is not None and _LL:
                srcs = {"bar": tx[2]}
                if _GNN is not None:
                    srcs["gnn"] = at_energy_gnn(tabs[2], ce, prec)
                for src, tb in srcs.items():
                    if tb is None:
                        continue
                    smz, swt = sticks(tb, sign, H_PEAKED, True, "bond")
                    for (e, a), v in ll_scores(mz, it, smz, swt, prec).items():
                        acc.setdefault(f"ll_{src}_e{e}_a{a}", []).append(v)
            if infer and _BAR is not None and tabs[2][8] is not None:
                grid[len(rows)][si] = np.array(
                    [
                        cos_score(
                            mz, it, *sticks(at_x(tabs[2], x), sign, H_PEAKED, True, "bond"), prec
                        )
                        for x in X_GRID
                    ]
                )
            if extra and _BAR is not None and tabs[2][8] is not None:
                n_all = n_atoms_all(tabs[2][9])
                x = energy_per_dof(ce, prec, n_all)
                x = X_DEFAULT if not np.isfinite(x) else x
                tb = at_x(tabs[2], x)
                surv = {}
                for g in {*(GAMMAS if comp else ()), *([0.5] if charge else [])}:
                    surv[g] = comp_survival(tabs[2], x, g)
                chw = None
                if charge:
                    chw = charge_weight(tabs[2], smi, "positive" if sign > 0 else "negative", ce)
                for name in extra:
                    if name in COMP_VARIANTS:
                        w = tb[6] * surv[COMP_VARIANTS[name]]
                    else:
                        g = CHARGE_VARIANTS[name]
                        w = tb[6] * chw * (surv[g] if g is not None else 1.0)
                    tw = (*tb[:6], w, w, *tb[8:])
                    smz, swt = sticks(tw, sign, H_PEAKED, True, "bond")
                    acc[name].append(cos_score(mz, it, smz, swt, prec))
            if _BAR is not None and np.isfinite(ce) and ce > 0:
                smz, swt = sticks(tx[2], sign, H_PEAKED, True, "bond")
                sh = it**2 / (it**2).sum()
                series.append((round(prec, 2), ce, mz, sh, smz, swt, prec))
                smz, swt = sticks(tx[2], sign, H_PEAKED, True, "surv")
                series_s.append((round(prec, 2), ce, mz, sh, smz, swt, prec))
            for name, (d, hp, iso, dw) in VARIANTS.items():
                if name in GNN_VARIANTS:
                    tb = at_energy_gnn(tabs[d], ce, prec)
                else:
                    tb = tx[d] if name in BARRIER_VARIANTS else tabs[d]
                smz, swt = sticks(tb, sign, hp, iso, dw)
                acc[name].append(cos_score(mz, it, smz, swt, prec))
            smz, _ = sticks(tabs[2], sign, H_FLAT, False, (1.0, 1.0))
            smz = np.sort(smz)
            tol = np.maximum(mz * PPM * 1e-6, DA)
            hit = np.searchsorted(smz, mz + tol, side="right") > np.searchsorted(smz, mz - tol)
            i2 = it**2
            acc["share"].append(float((i2 * hit).sum() / i2.sum()))
        res.update({k: float(np.mean(v)) if v else np.nan for k, v in acc.items()})
        if _BAR is not None:
            res["trend"] = trend_score(series)
            res["trend_surv"] = trend_score(series_s)
        res["n_frag"] = len(tabs[2][0])
        res["_n_all"] = n_atoms_all(tabs[2][9])
        rows.append(res)
    if infer and _BAR is not None:
        infer_energy(rows, grid, spectra)
    for r in rows:
        r.pop("_n_all", None)
    return rows


def infer_energy(rows, grid, spectra) -> None:
    """CE treated as unknown: per spectrum, the top INFER_TOP candidates by the pooled-table
    score vote on the energy (argmax of their mean cosine over X_GRID); every candidate is then
    scored at that energy (cos_infer). The true x and the inferred x are kept for the check."""
    ok = [i for i, r in enumerate(rows) if grid.get(i)]
    if not ok:
        return
    top = sorted(ok, key=lambda i: -np.nan_to_num(rows[i].get("cos_bond", np.nan), nan=-1))
    top = top[:INFER_TOP]
    xs = {}
    for si in range(len(spectra)):
        g = [grid[i][si] for i in top if si in grid[i]]
        if g:
            xs[si] = int(np.argmax(np.mean(g, 0)))
    for i in ok:
        v = [grid[i][si][j] for si, j in xs.items() if si in grid[i]]
        rows[i]["cos_infer"] = float(np.mean(v)) if v else np.nan
    n_all = rows[ok[0]]["_n_all"]
    rows[ok[0]]["x_pairs"] = json.dumps(
        [
            [energy_per_dof(spectra[si][4], spectra[si][2], n_all), float(X_GRID[j])]
            for si, j in xs.items()
        ]
    )


def rr(s: np.ndarray, a: np.ndarray) -> float:
    s = np.nan_to_num(s, nan=-np.inf)
    return 1.0 / (1 + int((s > s[a].max()).sum()))


def report(w: pd.DataFrame, cols) -> None:
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
    combos = [
        c for c in ("cos", "share", "cos_bond", "cos_barrier", "cos_infer", "cos_gnn") if c in w
    ] + sorted(c for c in w.columns if c.startswith("ll_"))
    if "trend" in w:  # trend added to the barrier count score (NaN = no CE series -> 0)
        t = w.groupby("qid").trend.transform(z).fillna(0)
        w["cos_barrier+trend"] = w.groupby("qid").cos_barrier.transform(z) + t
        w["sim+cos_barrier+trend"] = w.groupby("qid").sim.transform(z) + w["cos_barrier+trend"]
        cols = [*cols, "cos_barrier+trend", "sim+cos_barrier+trend"]
    if "trend_surv" in w and "cos_barrier_surv" in w:
        t = w.groupby("qid").trend_surv.transform(z).fillna(0)
        w["surv+trend_surv"] = w.groupby("qid").cos_barrier_surv.transform(z) + t
        w["cos_barrier+trend_surv"] = w.groupby("qid").cos_barrier.transform(z) + t
        w["sim+cos_barrier+trend_surv"] = (
            w.groupby("qid").sim.transform(z) + w["cos_barrier+trend_surv"]
        )
        cols = [*cols, "surv+trend_surv", "cos_barrier+trend_surv", "sim+cos_barrier+trend_surv"]
    for c in combos:
        w[f"sim+{c}"] = w.groupby("qid").sim.transform(z) + w.groupby("qid")[c].transform(z)
    cols = [*cols, *[f"sim+{c}" for c in combos]]
    out = []
    for (sp, _q), g in w.groupby(["split", "qid"]):
        a = g.is_answer.to_numpy()
        if a.any():
            out.append(
                {
                    "split": sp,
                    "qid": _q,
                    "cho": "N" not in g.formula.iloc[0],
                    "n": len(g),
                    **{c: rr(g[c].to_numpy(float), a) for c in cols},
                }
            )
    r = pd.DataFrame(out)
    if "trend" in cols:
        has = w.groupby("qid").trend.apply(lambda x: x.notna().any())
        sub = r[r.qid.map(has).fillna(False).astype(bool)]
        base = ["sim_tt", "sim", "cos_barrier", "cos_barrier_surv", "trend", "trend_surv"]
        sc = [c for c in base if c in r] + [c for c in r.columns if "trend" in c and "+" in c]
        sc = [*sc, *[c for c in ("sim+cos_barrier",) if c in r]]
        print(f"CE-series queries only ({len(sub)}):")
        print(sub.groupby("split")[sc].mean().round(3).T.to_string())
    print(f"within-formula MRR ({len(r)} queries; candidates median {r.n.median():.0f})")
    t = r.groupby("split")[cols].mean().T
    t2 = r[r.cho].groupby("split")[cols].mean().T.add_suffix(" CHO")
    t3 = r[r.n > 1].groupby("split")[cols].mean().T.add_suffix(" n>1")
    print(pd.concat([t, t2, t3], axis=1).round(3).to_string())
    print("random (1/n mean):", r.groupby("split").n.apply(lambda n: (1 / n).mean()).round(3))
    rng = np.random.default_rng(0)
    for sp, g in r.groupby("split"):
        pairs = [
            ("cos", "sim_tt"),
            ("sim+cos", "sim"),
            ("cos_infer", "sim_tt"),
            ("sim+cos_infer", "sim"),
            ("cos_gnn", "cos_barrier"),
            ("cos_gnn", "sim_tt"),
            ("sim+cos_gnn", "sim+cos_barrier"),
            ("sim+cos_gnn", "sim"),
        ]
        for c in sorted(c for c in g.columns if c.startswith("ll_")):
            pairs += [(c, "cos_gnn" if "_gnn_" in c else "cos_barrier")]
            pairs += [(f"sim+{c}", "sim+cos_gnn" if "_gnn_" in c else "sim+cos_barrier")]
        for c, ref in [(c, ref) for c, ref in pairs if c in g and ref in g]:
            d = (g[c] - g[ref]).to_numpy()
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            print(
                f"  {sp:14s} {c} - {ref}: {d.mean():+.3f} "
                f"({np.percentile(bs, 2.5):+.3f} .. {np.percentile(bs, 97.5):+.3f})"
            )


def load_queries(args, w, todo) -> dict:
    """{qid: (spectra, [(ik14, smiles)])} for the window's within-formula candidates, cached in
    --query-cache so later runs skip loading train rows, library and DB (~2 GB)."""
    cp = Path(args.query_cache)
    if cp.exists():
        with open(cp, "rb") as f:
            cache = pickle.load(f)
        if all(q in cache for q in todo):
            return cache
    db = pq.read_table(args.db, columns=["ik14", "smiles"]).to_pandas()
    smi_of = db.drop_duplicates("ik14").set_index("ik14").smiles
    del db
    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    sd = Path("artifacts/splits")
    want = set(w.qid)
    queries = {
        q.qid: q
        for q in build_queries(
            rows,
            pd.read_parquet(sd / "row_assign.parquet"),
            pd.read_parquet(sd / "structures.parquet"),
        )
        if q.qid in want
    }
    del rows
    lib = SpectralLibrary("artifacts/library")
    ce_of = pd.read_parquet(args.ce_cache, columns=["ce"]).ce.to_numpy(float)
    cache = {}
    for qid, q in queries.items():
        spectra = []
        for r, p, a in zip(q.rows, q.precursor_mz, q.adducts, strict=True):
            mz, it = lib.spectrum(r)
            spectra.append(
                (
                    np.asarray(mz, float),
                    np.asarray(it, float),
                    p,
                    1.0 if a.endswith("+") else -1.0,
                    ce_of[r],
                )
            )
        g = w[w.qid == qid]
        cache[qid] = (spectra, [(ik, smi_of[ik]) for ik in g.ik14])
    with open(cp, "wb") as f:
        pickle.dump(cache, f)
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-frag", type=int, default=6000)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/count_model.parquet")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--bond-table", default="")
    ap.add_argument("--barriers", default="")
    ap.add_argument("--infer-ce", action="store_true", help="also score with the CE hidden")
    ap.add_argument("--only", nargs="*", default=None, help="restrict the count variants")
    ap.add_argument("--ce-cache", default="artifacts/ce_inst_cache.parquet")
    ap.add_argument("--comp", action="store_true", help="competing-channel survival variants")
    ap.add_argument(
        "--proton", default="", help="charge-retention model, e.g. artifacts/models/proton_v1"
    )
    ap.add_argument("--query-cache", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--bond-gnn", default="", help="bond-stability GNN dir (casmi/models/bondgnn)")
    ap.add_argument("--variants", default="", help="ion-variant table (build_variant_table.py)")
    ap.add_argument(
        "--frag-select", action="store_true", help="cap fragments by physics weight (--barriers)"
    )
    args = ap.parse_args()

    cols = ["qid", "split", "ik14", "formula", "sim", "sim_tt", "sim_pf", "is_answer"]
    w = pd.read_parquet(args.windows, columns=cols)
    af = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(af)].drop_duplicates(["qid", "ik14"])
    qids = list(af.index)
    if args.max_queries:
        qids = qids[: args.max_queries]
        w = w[w.qid.isin(qids)]
    part = Path(args.out).with_suffix(".partial.parquet")
    done = pd.read_parquet(part) if part.exists() else pd.DataFrame(columns=["qid"])
    todo = [q for q in qids if q not in set(done.qid)]
    print(f"{len(qids)} queries, {len(w)} candidates; {len(todo)} to score", flush=True)

    if todo:
        cache = load_queries(args, w, todo)
        opts = {"infer": args.infer_ce, "comp": args.comp, "charge": bool(args.proton)}
        jobs = [(qid, cache[qid][1], cache[qid][0], args.max_frag, opts) for qid in todo]
        del cache
        acc, t0 = [done], time.time()
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with Pool(
            args.workers,
            initializer=_init,
            initargs=(
                args.bond_table,
                args.barriers,
                args.only,
                args.proton,
                args.bond_gnn,
                args.variants,
                args.frag_select,
            ),
        ) as pool:
            for i, res in enumerate(pool.imap_unordered(score_query, jobs), 1):
                acc.append(pd.DataFrame(res))
                if i % 25 == 0 or i == len(jobs):
                    pd.concat(acc, ignore_index=True).to_parquet(part, index=False)
                    print(f"  {i}/{len(jobs)} queries, {time.time() - t0:.0f}s", flush=True)
        done = pd.concat(acc, ignore_index=True)
    s = done.drop_duplicates(["qid", "ik14"])
    if "x_pairs" in s:
        xp = [p for v in s.x_pairs.dropna() for p in json.loads(v)]
        xp = [p for p in xp if p[0] is not None and np.isfinite(p[0])]
        if xp:
            a = np.log(np.array(xp, float))
            print(
                f"CE recovery ({len(a)} spectra with known CE): corr(log x_true, log x_hat) "
                f"{np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}, median x_true "
                f"{np.exp(np.median(a[:, 0])):.1f}, x_hat {np.exp(np.median(a[:, 1])):.1f}"
            )
        s = s.drop(columns="x_pairs")
    w = w.merge(s, on=["qid", "ik14"], how="left")
    w.to_parquet(args.out, index=False)
    _init(args.bond_table, args.barriers, args.only, gnn=args.bond_gnn, variants=args.variants)
    if args.variants:
        VARIANTS.update({k: None for k in VARIANT_SET})
    if args.comp:
        VARIANTS.update({k: None for k in COMP_VARIANTS})
    if args.proton:
        VARIANTS.update({k: None for k in CHARGE_VARIANTS})
    extra = [c for c in ("trend", "trend_surv", "cos_infer") if c in w]
    extra += sorted(c for c in w.columns if c.startswith("ll_"))
    report(w, ["sim_tt", "sim_pf", "sim", "share", *VARIANTS, *extra])


if __name__ == "__main__":
    main()

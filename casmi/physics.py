"""Training-free physics scorer: does a candidate's fragmentation explain a spectrum?

The "lego physics" of meta/plan_formula_density.md (milestones 1b-1d), validated on the
within-formula gate with scripts/count_model.py; this module is the pipeline version.

  1. Fragments: connected heavy-atom pieces after <= ``depth`` cleavages (casmi.fragment: one
     bridge bond, or a ring opened by two bonds of the same ring, per step); intact molecule
     dropped.
  2. Weight per fragment: product over its boundary bonds of p_b, the bond's cleavage
     probability at the spectrum's energy per vibrational mode x (casmi.bondtable: barriers
     fitted per bond key on training spectra; ring bonds sqrt so an opening weighs p_i p_j).
     Optional: x 2 P(this piece keeps the charge) for single cleavages (proton model), and
     competing-channel survival exp(-sum of internal rates at gamma x).
  3. One fragment, one unit: the weight is split over ion variants, H shifts k = -3..3 (fixed
     prior) x isotope envelope from the fragment's C/H/O/S counts; peaks of equal mass add up.
  4. Score: cosine(observed sqrt intensities, sqrt predicted counts), peaks 50 .. precursor - 0.5,
     mean over the molecule's spectra.

No learned weights except the counted bond table / fitted barriers (and the optional proton
model). Spectra: (mz, sqrt intensity, precursor m/z, +1 / -1 polarity, CE in eV or NaN).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from casmi.bondtable import BarrierTable, BondTable, bond_rates, energy_per_dof
from casmi.formula import M_H, M_PROTON
from casmi.fragment import FragmentConfig, Fragments, enumerate_fragments

RDLogger.DisableLog("rdApp.*")
D13C = 1.0033548
KS = np.arange(-3, 4)
H_PRIOR = np.array([0.02, 0.08, 0.35, 0.35, 0.12, 0.06, 0.02])  # k = -1 cut piece, 0 one H gained
PPM, DA, LOW, BIN = 10.0, 0.003, 50.0, 0.005
X_DEFAULT = 12.8  # energy per mode when the CE is unknown (median of the training bins)


@dataclass
class FragTable:
    mass: np.ndarray  # (K,) neutral fragment mass with its atoms' own H
    depth: np.ndarray
    env: np.ndarray  # (K, 3) isotope envelope M, M+1, M+2 (sums to 1)
    bound: np.ndarray  # (K, n_bonds) 1 if the bond has exactly one end in the fragment
    inner: np.ndarray  # (K, n_bonds) 1 if both ends inside
    ring: np.ndarray  # (n_bonds,) bond in a ring
    pairs: np.ndarray  # (n_pairs, 2) same-ring bond pairs
    pair_in: np.ndarray  # (K, n_pairs) both bonds of the pair inside
    mol: Chem.Mol
    fr: Fragments
    keep: np.ndarray  # indices into fr of the kept fragments (depth > 0)
    n_all: int  # all atoms incl. H (vibrational modes 3N - 6)


def frag_table(smiles: str, depth: int = 2, max_frag: int = 6000) -> FragTable | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumBonds() == 0:
        return None
    fr = enumerate_fragments(m, FragmentConfig(max_depth=depth, max_fragments=max_frag))
    if fr is None:
        return None
    sym = np.array([a.GetSymbol() for a in m.GetAtoms()])
    nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    keep = np.flatnonzero(fr.depth > 0)
    idx = [np.fromiter(fr.atoms[k], int) for k in keep]
    inside = np.zeros((len(idx), m.GetNumAtoms()), bool)
    for r, i in enumerate(idx):
        inside[r, i] = True
    u = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()])
    v = np.array([b.GetEndAtomIdx() for b in m.GetBonds()])
    nc = np.array([(sym[i] == "C").sum() for i in idx])
    no = np.array([(sym[i] == "O").sum() for i in idx])
    ns = np.array([(sym[i] == "S").sum() for i in idx])
    nhf = np.array([nh[i].sum() for i in idx])
    r1 = 0.0107 * nc + 0.000115 * nhf + 0.00038 * no + 0.0079 * ns
    r2 = r1**2 / 2 + 0.00205 * no + 0.0442 * ns
    env = np.stack([np.ones_like(r1), r1, r2], 1)
    env /= env.sum(1, keepdims=True)
    inner = (inside[:, u] & inside[:, v]).astype(float)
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
    pair_in = (
        inner[:, pairs[:, 0]] * inner[:, pairs[:, 1]] if len(pairs) else np.zeros((len(idx), 0))
    )
    return FragTable(
        mass=fr.masses[keep],
        depth=fr.depth[keep],
        env=env,
        bound=(inside[:, u] ^ inside[:, v]).astype(float),
        inner=inner,
        ring=np.array([b.IsInRing() for b in m.GetBonds()]),
        pairs=pairs,
        pair_in=pair_in,
        mol=m,
        fr=fr,
        keep=keep,
        n_all=m.GetNumAtoms() + int(nh.sum()),
    )


def sticks(t: FragTable, sign: float, w: np.ndarray):
    """Ion sticks (m/z, weight): each fragment's weight split over H shifts x isotopes."""
    hp = H_PRIOR / H_PRIOR.sum()
    dm = np.array([0.0, D13C, 2 * D13C])
    mz = t.mass[:, None, None] + sign * M_PROTON + KS[None, :, None] * M_H + dm[None, None, :]
    wt = w[:, None, None] * hp[None, :, None] * t.env[:, None, :]
    ok = wt > 0
    return mz[ok], wt[ok]


def cosine(mz, it, smz, swt, prec: float) -> float:
    """cosine(observed sqrt intensities, sqrt predicted counts) on LOW .. prec - 0.5."""
    keep = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[keep], swt[keep]
    ok = (mz >= LOW) & (mz < prec - 0.5)
    mz, it = mz[ok], it[ok]
    if not len(smz) or not len(mz) or it.sum() <= 0:
        return 0.0
    o = np.argsort(smz)
    smz, cw = smz[o], np.concatenate([[0.0], np.cumsum(swt[o])])
    tol = np.maximum(mz * PPM * 1e-6, DA)
    lo, hi = np.searchsorted(smz, mz - tol), np.searchsorted(smz, mz + tol, side="right")
    at = np.sqrt(np.maximum(cw[hi] - cw[lo], 0))
    b = np.bincount(np.floor((smz - LOW) / BIN).astype(np.int64), weights=swt[o])
    return float((it * at).sum() / (np.linalg.norm(it) * np.sqrt(b.sum()) + 1e-12))


class PhysicsScorer:
    """``barriers``: casmi.bondtable.BarrierTable path prefix (energy-resolved p_b); ``bond_table``:
    pooled BondTable, used when a spectrum's CE is unknown and ``infer_ce`` is off; ``proton``:
    casmi.models.proton model dir (charge retention); ``gamma``: competing-channel survival at
    x_f = gamma x (None = off)."""

    def __init__(
        self,
        barriers: str,
        bond_table: str = "",
        proton: str = "",
        depth: int = 2,
        max_frag: int = 6000,
        gamma: float | None = None,
        cache_size: int = 48,  # fragment tables are several MB each (K x n_bonds matrices)
    ):
        self.bar = BarrierTable(barriers)
        self.bt = BondTable(bond_table) if bond_table else None
        self.proton = None
        if proton:
            from casmi.models.proton import ProtonScorer

            self.proton = ProtonScorer(proton, fp_cache=5000)
        self.depth, self.max_frag, self.gamma = depth, max_frag, gamma
        self._tabs: OrderedDict = OrderedDict()
        self._charge: OrderedDict = OrderedDict()
        self.cache_size = cache_size

    def table(self, smiles: str, depth: int | None = None) -> FragTable | None:
        key = (smiles, depth or self.depth)
        if key in self._tabs:
            self._tabs.move_to_end(key)
            return self._tabs[key]
        t = frag_table(smiles, key[1], self.max_frag)
        self._tabs[key] = t
        if len(self._tabs) > self.cache_size:
            self._tabs.popitem(last=False)
        return t

    def charge(self, t: FragTable, smiles: str, mode: str, ce: float) -> np.ndarray:
        """2 P(piece keeps the charge) for both halves of each single cleavage, 1 deeper."""
        ce10 = 40.0 if not np.isfinite(ce) or ce <= 0 else float(round(ce, -1))
        key = (smiles, len(t.mass), mode, ce10)
        if key in self._charge:
            return self._charge[key]
        fr, mol = t.fr, t.mol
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
                bd
                for bd in mol.GetBonds()
                if (bd.GetBeginAtomIdx() in a) != (bd.GetEndAtomIdx() in a)
            ]
            orders.append(cut[0].GetBondTypeAsDouble() if len(cut) == 1 else 1.0)
            pairs.append((sa, sb))
            idx.append((i, j))
        if pairs:
            prob = self.proton.prob(pairs, mode, orders, [ce10] * len(pairs))
            for (i, j), q in zip(idx, prob, strict=True):
                p[i], p[j] = float(q), 1.0 - float(q)
        out = 2.0 * p[t.keep]
        self._charge[key] = out
        if len(self._charge) > 4 * self.cache_size:
            self._charge.popitem(last=False)
        return out

    def weights(self, t: FragTable, smiles: str, x: float, sign: float, ce: float) -> np.ndarray:
        if np.isfinite(x):
            p = np.clip(self.bar.bond_p(t.mol, x), 1e-4, 1 - 1e-4)
        elif self.bt is not None:
            p = np.clip(self.bt.bond_p(t.mol), 1e-4, 1 - 1e-4)
        else:
            x = X_DEFAULT
            p = np.clip(self.bar.bond_p(t.mol, x), 1e-4, 1 - 1e-4)
        w = np.exp(t.bound @ np.log(p))
        if self.gamma is not None:
            k = bond_rates(self.bar, t.mol, self.gamma * (x if np.isfinite(x) else X_DEFAULT))
            tot = t.inner @ np.where(t.ring, 0.0, k)
            if len(t.pairs):
                tot = tot + t.pair_in @ np.sqrt(k[t.pairs[:, 0]] * k[t.pairs[:, 1]])
            w = w * np.exp(-tot)
        if self.proton is not None:
            w = w * self.charge(t, smiles, "positive" if sign > 0 else "negative", ce)
        return w

    def score(self, smiles: str, spectra, depth: int | None = None) -> float:
        """Mean cosine over the spectra; NaN if the molecule cannot be fragmented."""
        t = self.table(smiles, depth)
        if t is None:
            return np.nan
        out = []
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            x = energy_per_dof(ce, prec, t.n_all)
            w = self.weights(t, smiles, x, sign, ce)
            smz, swt = sticks(t, sign, w)
            out.append(cosine(mz, it, smz, swt, prec))
        return float(np.mean(out)) if out else np.nan

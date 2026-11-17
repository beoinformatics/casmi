"""Factorised forward model (meta/ideas_plan.md, track 4 step 5): a depth-1 predicted spectrum for
a candidate structure from two learned factors,

    intensity(ion of half A of cleavage k)
        = P(k observed | fragments, energy) * I(k) * P(A keeps charge | fragments)

with P(k observed), I(k) from casmi.models.proton.CleavageProbModel and P(A keeps charge) from
ProtonModel. Both are local functions of the two fragments, learned from millions of labelled
cleavages across scaffolds (EXPERIMENTS 2026-11-17), so unlike a whole-molecule forward model
they have nothing to memorise. ``FactorisedForward.score`` mirrors casmi.models.cleavage
ForwardScorer.score: cosine of sqrt intensities over distinct fragment masses, observed peaks
matched within tolerance over -2..+2 hydrogen shifts.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem

from casmi import chem
from casmi.formula import M_H, M_PROTON
from casmi.models.cleavage import bond_table


def fragment_pairs(smiles: str):
    """Per bridge bond: (u, v, n_atoms_a, mass_a, mass_b, frag_a, frag_b, bond_order); masses
    with the fragments' own hydrogens (as in the intact molecule)."""
    mol = Chem.MolFromSmiles(smiles)
    bt = bond_table(smiles)
    if mol is None or bt is None:
        return []
    atom_mass = np.array(
        [chem.element_mass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()]
    )
    total = atom_mass.sum()
    out = []
    for k, side in enumerate(bt.sides):
        if side is None:
            continue
        u, v = int(bt.bonds[k][0]), int(bt.bonds[k][1])
        a = [int(x) for x in side]
        b = sorted(set(range(mol.GetNumAtoms())) - set(a))
        if not a or not b:
            continue
        try:
            fa = Chem.MolFragmentToSmiles(mol, atomsToUse=a, canonical=True)
            fb = Chem.MolFragmentToSmiles(mol, atomsToUse=b, canonical=True)
        except Exception:
            continue
        ma = float(atom_mass[a].sum())
        order = mol.GetBondBetweenAtoms(u, v).GetBondTypeAsDouble()
        out.append((u, v, len(a), ma, float(total - ma), fa, fb, order))
    return out


class FactorisedForward:
    def __init__(self, proton, cleave, ppm: float = 15.0, min_da: float = 0.003, cache: int = 4096):
        """``proton``: ProtonScorer, ``cleave``: CleavageProbScorer."""
        self.proton, self.cleave, self.ppm, self.min_da = proton, cleave, ppm, min_da
        self._pairs = lru_cache(maxsize=cache)(fragment_pairs)
        self._pred = lru_cache(maxsize=cache)(self._predict_uncached)
        self._pred2 = lru_cache(maxsize=cache)(self._predict2_uncached)

    def _predict_uncached(self, smiles: str, mode: str, ce: float):
        """(masses, intensities) of the predicted depth-1 ions (neutral fragment masses; the
        charge carrier is added at matching time)."""
        pairs = self._pairs(smiles)
        if not pairs:
            return np.zeros(0), np.zeros(0)
        frags = [(fa, fb) for _, _, _, _, _, fa, fb, _ in pairs]
        orders = [o for *_, o in pairs]
        ces = [ce] * len(pairs)
        p_obs, inten = self.cleave.predict(frags, mode, orders, ces)
        p_a = self.proton.prob(frags, mode, orders, ces)
        masses = np.array([[ma, mb] for _, _, _, ma, mb, _, _, _ in pairs]).ravel()
        # intensities on the 0..1 relative scale (the model predicts log1p(100 * I))
        weight = (p_obs * inten / 100.0)[:, None] * np.column_stack([p_a, 1.0 - p_a])
        return masses, weight.ravel()

    def predict(self, smiles: str, mode: str, ce: float = -1.0, depth: int = 1):
        ce = float(round(ce if ce is not None else -1.0))
        if depth <= 1:
            return self._pred(smiles, mode, ce)
        return self._pred2(smiles, mode, ce)

    def _predict2_uncached(self, smiles: str, mode: str, ce: float, top: int = 8, decay=0.5):
        """Depth 2: the charged half of each strong depth-1 cleavage fragments again with the same
        two factors; secondary ions get weight = parent weight * decay * P(obs) * I * P(side)."""
        pairs = self._pairs(smiles)
        m1, w1 = self._pred(smiles, mode, ce)
        if not pairs or len(m1) == 0:
            return m1, w1
        halves = [h for _, _, _, _, _, fa, fb, _ in pairs for h in (fa, fb)]  # aligned with w1
        order = np.argsort(-w1)[:top]
        masses, weights = [m1], [w1]
        for i in order:
            if w1[i] <= 0:
                continue
            sub_pairs = self._pairs(halves[i])
            if not sub_pairs:
                continue
            frags = [(fa, fb) for _, _, _, _, _, fa, fb, _ in sub_pairs]
            orders = [o for *_, o in sub_pairs]
            ces = [ce] * len(sub_pairs)
            p_obs, inten = self.cleave.predict(frags, mode, orders, ces)
            p_a = self.proton.prob(frags, mode, orders, ces)
            m2 = np.array([[ma, mb] for _, _, _, ma, mb, _, _, _ in sub_pairs]).ravel()
            w2 = (w1[i] * decay * p_obs * inten / 100.0)[:, None] * np.column_stack(
                [p_a, 1.0 - p_a]
            )
            masses.append(m2)
            weights.append(w2.ravel())
        return np.concatenate(masses), np.concatenate(weights)

    def score(self, smiles: str, spectra, precursor_mz, adducts, ces=None, depth: int = 1) -> float:
        """Mean over spectra of cos(sqrt predicted, sqrt observed) over distinct predicted masses,
        each matched to the best observed peak within tolerance over H shifts -2..+2; nan if the
        candidate has no bridge cleavage."""
        vals = []
        ces = list(ces) if ces is not None else [-1.0] * len(spectra)
        for (mz, it), _pmz, add, ce in zip(spectra, precursor_mz, adducts, ces, strict=True):
            try:
                pos = chem.parse_adduct(add).charge > 0
            except ValueError:
                pos = True
            masses, w = self.predict(smiles, "positive" if pos else "negative", ce, depth)
            if len(masses) == 0 or w.sum() <= 0:
                continue
            # merge predictions per distinct mass (10 mDa bins)
            key = np.round(masses * 100).astype(np.int64)
            uniq, inv = np.unique(key, return_inverse=True)
            pred = np.zeros(len(uniq))
            np.add.at(pred, inv, w)
            um = uniq / 100.0
            sign = 1.0 if pos else -1.0
            mz = np.asarray(mz, float)
            it = np.asarray(it, float)
            obs = np.zeros(len(um))
            for i, m0 in enumerate(um):
                best = 0.0
                for h in range(-2, 3):
                    target = m0 + sign * M_PROTON + h * M_H
                    tol = max(target * self.ppm * 1e-6, self.min_da)
                    j = np.searchsorted(mz, target - tol)
                    k = np.searchsorted(mz, target + tol, side="right")
                    if k > j:
                        best = max(best, float(it[j:k].max()))
                obs[i] = best
            if obs.sum() <= 0:
                vals.append(0.0)
                continue
            a, b = np.sqrt(pred), np.sqrt(obs / obs.sum())
            vals.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
        return float(np.mean(vals)) if vals else float("nan")

    def score_share(
        self,
        smiles: str,
        spectra,
        precursor_mz,
        adducts,
        ces=None,
        min_rel: float = 0.02,
        depth: int = 1,
    ) -> float:
        """Share of observed intensity (below the precursor) explained by predicted depth-1 ions
        whose predicted weight is >= min_rel of the strongest prediction; mean over spectra."""
        vals = []
        ces = list(ces) if ces is not None else [-1.0] * len(spectra)
        for (mz, it), pmz, add, ce in zip(spectra, precursor_mz, adducts, ces, strict=True):
            try:
                pos = chem.parse_adduct(add).charge > 0
            except ValueError:
                pos = True
            masses, w = self.predict(smiles, "positive" if pos else "negative", ce, depth)
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            keep = mz < pmz - 0.5
            mz, it = mz[keep], it[keep]
            if len(mz) == 0 or it.sum() <= 0:
                continue
            if len(masses) == 0 or w.max() <= 0:
                vals.append(0.0)
                continue
            sign = 1.0 if pos else -1.0
            strong = np.sort(masses[w >= min_rel * w.max()])
            targets = np.concatenate([strong + sign * M_PROTON + h * M_H for h in range(-2, 3)])
            targets.sort()
            tol = np.maximum(mz * self.ppm * 1e-6, self.min_da)
            lo = np.searchsorted(targets, mz - tol)
            hi = np.searchsorted(targets, mz + tol, side="right")
            vals.append(float(it[hi > lo].sum() / it.sum()))
        return float(np.mean(vals)) if vals else float("nan")

"""Per-peak sub-formula annotation (input layer of the substructure model, MIST-style).

Given the (candidate or true) molecular formula, every fragment peak below the precursor gets the
sub-formula that explains it with the smallest mass error, for the ion types the adduct allows
(see ``casmi.formula._ion_shifts``). Unexplained peaks get ``ok = False``. The annotation is
formula-conditional: at inference a spectrum is annotated once per distinct formula in the
candidate window (median 6-7), at training with the true formula.

Output per peak: element counts (``ELEMENTS`` order), ion-type index, signed mass error (ppm),
number of alternative sub-formulas within tolerance (ambiguity), and the neutral loss
(precursor formula minus fragment formula) as element counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from casmi import chem
from casmi.formula import M_C, M_H, FormulaConfig, _ion_shifts, parse_formula

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")


@dataclass(frozen=True)
class _Combos:
    counts: np.ndarray  # (K, n_het) heteroatom counts per combination (ELEMENTS[2:] order)
    masses: np.ndarray  # (K,)
    n_count: np.ndarray  # (K,)
    c_max: int
    h_max: int


@cache
def _combos(formula: str, max_combos: int = 200_000) -> _Combos | None:
    try:
        counts = parse_formula(formula)
    except ValueError:
        return None
    if any(e not in ELEMENTS for e in counts):
        return None
    het = ELEMENTS[2:]
    sizes = [counts.get(e, 0) + 1 for e in het]
    if int(np.prod(sizes)) > max_combos:
        return None
    grids = np.meshgrid(*[np.arange(s) for s in sizes], indexing="ij")
    cnt = np.stack([g.ravel() for g in grids], axis=1).astype(np.int16)
    masses = cnt @ np.array([chem.element_mass(e) for e in het])
    return _Combos(cnt, masses, cnt[:, 0].astype(np.int64), counts.get("C", 0), counts.get("H", 0))


@dataclass
class PeakAnnotation:
    ok: np.ndarray  # (P,) bool
    counts: np.ndarray  # (P, len(ELEMENTS)) fragment element counts (0 where not ok)
    loss: np.ndarray  # (P, len(ELEMENTS)) neutral loss counts (parent - fragment)
    ion: np.ndarray  # (P,) index into the adduct's ion shifts (-1 where not ok)
    ppm: np.ndarray  # (P,) signed mass error
    n_alt: np.ndarray  # (P,) number of sub-formulas within tolerance


def annotate(
    formula: str, mz, precursor_mz: float, adduct: str, cfg: FormulaConfig = FormulaConfig()
) -> PeakAnnotation:
    mz = np.asarray(mz, dtype=np.float64)
    p = len(mz)
    n_el = len(ELEMENTS)
    out = PeakAnnotation(
        ok=np.zeros(p, bool),
        counts=np.zeros((p, n_el), np.int16),
        loss=np.zeros((p, n_el), np.int16),
        ion=np.full(p, -1, np.int8),
        ppm=np.zeros(p, np.float32),
        n_alt=np.zeros(p, np.int16),
    )
    cb = _combos(formula)
    if cb is None or p == 0:
        return out
    parent = parse_formula(formula)
    parent_vec = np.array([parent.get(e, 0) for e in ELEMENTS], np.int16)
    tol = np.maximum(mz * cfg.ppm * 1e-6, cfg.min_da)
    c = np.arange(cb.c_max + 1, dtype=np.float64)[:, None]  # (C+1, 1)
    h_bound = 2 * c + cb.n_count[None, :] + 3
    best_err = np.full(p, np.inf)
    usable = mz < precursor_mz - cfg.precursor_gap
    for si, shift in enumerate(_ion_shifts(adduct)):
        for i in np.flatnonzero(usable):
            rem = (mz[i] - shift) - cb.masses[None, :] - M_C * c
            h = np.rint(rem / M_H)
            err = rem - h * M_H
            good = (h >= 0) & (h <= cb.h_max) & (h <= h_bound) & (np.abs(err) <= tol[i])
            if not good.any():
                continue
            ci, ki = np.nonzero(good)
            out.n_alt[i] += len(ci)
            j = int(np.argmin(np.abs(err[ci, ki])))
            e = float(err[ci[j], ki[j]])
            if abs(e) < best_err[i]:
                best_err[i] = abs(e)
                out.ok[i] = True
                out.counts[i, 0] = ci[j]
                out.counts[i, 1] = int(h[ci[j], ki[j]])
                out.counts[i, 2:] = cb.counts[ki[j]]
                out.ion[i] = si
                out.ppm[i] = e / mz[i] * 1e6  # observed minus theoretical
    out.loss[out.ok] = parent_vec[None, :] - out.counts[out.ok]
    return out

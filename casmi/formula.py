"""Formula-level evidence: how much of a spectrum a candidate *formula* can explain.

For every fragment peak we ask whether some sub-formula of the candidate (bounded element counts)
matches the peak's neutral fragment mass within tolerance, for the ion types the adduct allows
(protonated / deprotonated, radical, and the adduct's own cation). A peak with no sub-formula is
evidence against the formula. The score is the explained share of (preprocessed) intensity.

The decomposition is exact and vectorised: enumerate heteroatom combinations once per formula,
then solve for the carbon and hydrogen counts of each peak in closed form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import numpy as np

from casmi import chem

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
M_C, M_H = 12.0, 1.00782503207
M_PROTON = 1.007276466812


_CHARGE_RE = re.compile(r"[+-]\d*$")


def parse_formula(formula: str) -> dict[str, int]:
    """Element counts; a trailing charge (``C14H13N2O+``) is accepted and ignored."""
    formula = _CHARGE_RE.sub("", formula.strip())
    out: dict[str, int] = {}
    pos = 0
    for m in _ELEM_RE.finditer(formula):
        if m.start() != pos:
            raise ValueError(f"cannot parse formula {formula!r}")
        out[m.group(1)] = out.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
        pos = m.end()
    if pos != len(formula) or not out:
        raise ValueError(f"cannot parse formula {formula!r}")
    return out


@dataclass(frozen=True)
class FormulaConfig:
    ppm: float = 15.0  # fragment-mass tolerance (fragments are less accurate than precursors)
    min_da: float = 0.003  # tolerance floor at low m/z
    precursor_gap: float = 0.5  # ignore peaks within this of the precursor (and above it)
    max_hetero_combos: int = 200_000  # safety cap on the heteroatom enumeration


@dataclass(frozen=True)
class _Hetero:
    masses: np.ndarray  # (K,) summed heteroatom masses per combination
    n_count: np.ndarray  # (K,) nitrogen count per combination (for the H bound)
    c_max: int
    h_max: int


@cache
def _ion_shifts(adduct: str) -> tuple[float, ...]:
    """m/z = neutral fragment mass + shift, for the ion types fragments of this adduct form."""
    a = chem.parse_adduct(adduct)
    sign = 1 if a.charge > 0 else -1
    shifts = {sign * M_PROTON, -a.charge * chem.ELECTRON_MASS}  # [f+H]+/[f-H]- and radical ions
    if a.delta > 1.5:  # a cation heavier than H+ (Na, K, NH4, ...): fragments may keep it
        shifts.add(a.offset)
    return tuple(sorted(shifts))


class FormulaScorer:
    def __init__(self, cfg: FormulaConfig = FormulaConfig()):
        self.cfg = cfg
        self._cache: dict[str, _Hetero | None] = {}

    # ---- per-formula setup
    def _hetero(self, formula: str) -> _Hetero | None:
        if formula in self._cache:
            return self._cache[formula]
        try:
            counts = parse_formula(formula)
        except ValueError:
            self._cache[formula] = None
            return None
        c_max, h_max = counts.pop("C", 0), counts.pop("H", 0)
        elems = sorted(counts)
        n_comb = int(np.prod([counts[e] + 1 for e in elems])) if elems else 1
        if n_comb > self.cfg.max_hetero_combos:
            self._cache[formula] = None
            return None
        grids = np.meshgrid(*[np.arange(counts[e] + 1) for e in elems], indexing="ij")
        masses = np.zeros(n_comb)
        n_count = np.zeros(n_comb, dtype=np.int64)
        for e, g in zip(elems, grids, strict=True):
            masses += chem.element_mass(e) * g.ravel()
            if e == "N":
                n_count = g.ravel().astype(np.int64)
        h = _Hetero(masses, n_count, c_max, h_max)
        self._cache[formula] = h
        return h

    # ---- scoring
    def explained(self, formula: str, mz, precursor_mz: float, adduct: str) -> np.ndarray:
        """Boolean per peak: can some sub-formula of ``formula`` produce this peak?"""
        mz = np.asarray(mz, dtype=np.float64)
        ok = np.zeros(len(mz), dtype=bool)
        het = self._hetero(formula)
        if het is None or len(mz) == 0:
            return ok
        tol = np.maximum(mz * self.cfg.ppm * 1e-6, self.cfg.min_da)
        c = np.arange(het.c_max + 1, dtype=np.float64)[:, None]  # (C+1, 1)
        # H bound (loose valence rule): H <= 2C + N + 2, +1 for radical ions
        h_bound = 2 * c + het.n_count[None, :] + 3  # (C+1, K)
        for shift in _ion_shifts(adduct):
            r = mz - shift  # neutral fragment mass per peak
            for i in np.flatnonzero(~ok):
                rem = r[i] - het.masses[None, :] - M_C * c  # (C+1, K) mass left for hydrogens
                h = np.rint(rem / M_H)
                good = (
                    (h >= 0) & (h <= het.h_max) & (h <= h_bound) & (np.abs(rem - h * M_H) <= tol[i])
                )
                if good.any():
                    ok[i] = True
        return ok

    def score_spectrum(self, formula: str, mz, intensity, precursor_mz: float, adduct: str):
        """(explained intensity share, n peaks considered). Peaks at/above the precursor are
        skipped: the precursor explains itself and says nothing about the formula."""
        mz = np.asarray(mz, dtype=np.float64)
        it = np.asarray(intensity, dtype=np.float64)
        keep = mz < precursor_mz - self.cfg.precursor_gap
        mz, it = mz[keep], it[keep]
        if len(mz) == 0 or it.sum() <= 0:
            return np.nan, 0
        ok = self.explained(formula, mz, precursor_mz, adduct)
        return float(it[ok].sum() / it.sum()), int(len(mz))

    def score(self, formula: str, spectra, precursor_mz, adducts) -> float:
        """Mean explained share over a molecule's spectra (nan if no usable peaks)."""
        vals = [
            self.score_spectrum(formula, mz, it, p, a)[0]
            for (mz, it), p, a in zip(spectra, precursor_mz, adducts, strict=True)
        ]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else np.nan

    def score_formulas(self, formulas, spectra, precursor_mz, adducts) -> dict[str, float]:
        return {f: self.score(f, spectra, precursor_mz, adducts) for f in set(formulas)}

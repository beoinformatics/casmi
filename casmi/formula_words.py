"""Formula words (meta/plan_formula_words.md): a candidate's spectrum as a distribution over its
heavy-atom compositions.

Given a molecular formula S, a precursor and an adduct:
- ``vocabulary`` lists the words: every heavy-atom composition (no H) that is a sub-composition
  of S, times a carrier: 0 = the ion is charged by H+ / H- (or is a radical; the H count
  decides), 1 = the adduct's ion is retained (Na+ / K+ in [M+Na]+ / [M+K]+, Cl- in [M+Cl]-).
  Per word, the allowed ion H counts are 0 .. the DBE >= -0.5 limit (no upper DBE bound:
  each consecutive closed-shell loss raises the DBE by up to 1, e.g. glucose -H2O -H2O),
  and at least one of them must put the ion in LOW .. precursor - 0.5.
- ``annotate`` gives, for each measured peak, all (word, ion H) pairs within tolerance.
  Counting the ion's H directly makes [f+H]+ and the isobaric radical (f+H).+ the same
  alternative, not two.

Ion mass = heavy mass + h * M_H (+ carrier mass) - charge * electron, where h is the ion's own
H count (for [f+H]+ that includes the added proton).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from casmi.chem import ELECTRON_MASS, element_mass, parse_adduct
from casmi.formula import parse_formula

HEAVY = ("C", "N", "O", "P", "S", "F", "Cl", "Br", "I")
HAL = [HEAVY.index(e) for e in ("F", "Cl", "Br", "I")]
M_H = element_mass("H")
HEAVY_MASS = np.array([element_mass(e) for e in HEAVY])
CARRIER_OF = {"[M+Na]+": "Na", "[M+K]+": "K", "[M+Cl]-": "Cl"}  # ion retained by fragments
LOW = 50.0
PPM, MIN_DA = 15.0, 0.003  # fragments: as casmi.formula.FormulaConfig
MAX_WORDS = 20_000


@dataclass
class Vocab:
    formula: str
    adduct: str
    charge: int  # +1 / -1
    counts: np.ndarray  # (K, 9) int16 heavy-atom counts (HEAVY order)
    carrier: np.ndarray  # (K,) int8: 0 H / radical, 1 adduct ion retained
    base: np.ndarray  # (K,) ion mass without H: heavy + carrier - charge * e
    hmin: np.ndarray  # (K,) int16 allowed ion H counts hmin .. hmax
    hmax: np.ndarray
    s_counts: np.ndarray  # (9,) heavy counts of S
    s_h: int  # H count of S
    dbe_s: float

    def __len__(self) -> int:
        return len(self.counts)

    def loss(self) -> np.ndarray:
        """(K, 9) heavy-atom counts of the neutral loss S - word (carrier excluded)."""
        return self.s_counts[None, :] - self.counts

    def ion_mass(self, k: int, h: int) -> float:
        return float(self.base[k] + h * M_H)


def dbe(counts: np.ndarray, h) -> np.ndarray:
    """Ring + double-bond equivalents of formulas with heavy ``counts`` (..., 9) and H ``h``."""
    c, n, p = counts[..., 0], counts[..., 1], counts[..., 3]
    x = counts[..., HAL].sum(-1)
    return c - (np.asarray(h) + x) / 2 + (n + p) / 2 + 1


def vocabulary(formula: str, precursor_mz: float, adduct: str, max_words: int = MAX_WORDS) -> Vocab:
    """All words of ``formula`` for this precursor and adduct (see module docstring)."""
    f = parse_formula(formula)
    unknown = set(f) - set(HEAVY) - {"H"}
    if unknown:
        raise ValueError(f"{formula}: elements outside {HEAVY}: {sorted(unknown)}")
    s = np.array([f.get(e, 0) for e in HEAVY], np.int16)
    sh = int(f.get("H", 0))
    a = parse_adduct(adduct)
    z = 1 if a.charge > 0 else -1
    dbe_s = float(dbe(s, sh))
    grid = np.array(list(itertools.product(*[range(int(n) + 1) for n in s])), np.int16)
    grid = grid[grid.sum(1) > 0]
    carriers = [(0, 0.0)]
    if adduct in CARRIER_OF:
        carriers.append((1, element_mass(CARRIER_OF[adduct])))
    hi_mz = precursor_mz - 0.5
    out = []
    for cid, cm in carriers:
        heavy = grid @ HEAVY_MASS
        base = heavy + cm - z * ELECTRON_MASS
        # ion H counts: h >= 0 and dbe(h) >= -0.5 (valence). No upper DBE bound: consecutive
        # closed-shell losses each raise it by up to 1 (glucose -H2O -H2O: DBE 1 -> 3); a
        # bound DBE(S) + 1.5 lost 5 % of the top-3 intensity on the gate (2026-11-24)
        d0 = dbe(grid, 0)
        h_hi = np.floor(2 * (d0 + 0.5)).astype(np.int64)  # dbe >= -0.5
        h_lo = np.zeros(len(grid), np.int64)
        h_hi = np.minimum(h_hi, sh + 2)
        # the allowed range must reach the m/z window
        h_lo = np.maximum(h_lo, np.ceil((LOW - base) / M_H).astype(np.int64))
        h_hi = np.minimum(h_hi, np.floor((hi_mz - base) / M_H).astype(np.int64))
        ok = h_hi >= h_lo
        out.append((grid[ok], np.full(ok.sum(), cid, np.int8), base[ok], h_lo[ok], h_hi[ok]))
    counts, car, base, lo, hi = (np.concatenate(x) for x in zip(*out, strict=True))
    if len(counts) > max_words:  # largest molecules: keep the lightest losses (most likely ions)
        keep = np.argsort((s[None, :] - counts).sum(1), kind="stable")[:max_words]
        keep.sort()
        counts, car, base, lo, hi = counts[keep], car[keep], base[keep], lo[keep], hi[keep]
    return Vocab(
        formula,
        adduct,
        z,
        counts,
        car,
        base,
        lo.astype(np.int16),
        hi.astype(np.int16),
        s,
        sh,
        dbe_s,
    )


@dataclass
class Annotation:
    """Per peak (indices into the input order): alternatives as flat arrays."""

    peak: np.ndarray  # (A,) peak index
    word: np.ndarray  # (A,) word index
    h: np.ndarray  # (A,) ion H count
    ppm: np.ndarray  # (A,) signed error, observed - theoretical
    n_alt: np.ndarray  # (P,) alternatives per peak (0 = unexplained)


def annotate(v: Vocab, mz, ppm: float = PPM, min_da: float = MIN_DA) -> Annotation:
    """All (word, H) pairs whose ion mass lies within tolerance of each peak."""
    mz = np.asarray(mz, np.float64)
    tol = np.maximum(mz * ppm * 1e-6, min_da)
    h = np.rint((mz[:, None] - v.base[None, :]) / M_H)  # (P, K) nearest H count
    err = mz[:, None] - (v.base[None, :] + h * M_H)
    good = (np.abs(err) <= tol[:, None]) & (h >= v.hmin[None, :]) & (h <= v.hmax[None, :])
    p, k = np.nonzero(good)
    return Annotation(
        peak=p.astype(np.int32),
        word=k.astype(np.int32),
        h=h[p, k].astype(np.int16),
        ppm=(err[p, k] / mz[p] * 1e6).astype(np.float32),
        n_alt=np.bincount(p, minlength=len(mz)).astype(np.int16),
    )


def word_label(v: Vocab, k: int, h: int | None = None) -> str:
    """Human-readable ion formula, e.g. 'C6H11O5+' or 'C4O2 (Na)'."""
    parts = []
    for e, n in zip(HEAVY, v.counts[k], strict=True):
        if e == "C" and n:
            parts.append(f"C{n if n > 1 else ''}")
            if h is not None and h:
                parts.append(f"H{h if h > 1 else ''}")
        elif n:
            parts.append(f"{e}{n if n > 1 else ''}")
    if not v.counts[k][0] and h:
        parts.insert(0, f"H{h if h > 1 else ''}")
    s = "".join(parts)
    if v.carrier[k]:
        s += CARRIER_OF[v.adduct]
    return s + ("+" if v.charge > 0 else "-")

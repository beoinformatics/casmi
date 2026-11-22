"""Spectrum vs synthetic spectrum similarities on one alignment (user, 2026-11-22: the cosine is
sensitive to single outlier peaks and brittle peak heights).

``aligned`` lines up a measured spectrum (m/z, SQRT intensities, as stored in the library) with
a synthetic one (m/z, predicted shares): predicted ions within tolerance of a measured peak are
summed onto it; measured peaks without a prediction get 0, predicted masses (binned to 0.01)
without a measured peak get measured 0. Range LOW .. precursor - 0.5, as for the cosine.

- ``entropy_similarity``: Li et al., Nature Methods 18, 1524 (2021): spectra normalised to sum 1,
  low-entropy spectra (S < 3) flattened by I ** (0.25 + 0.25 S), then
  1 - (2 S((A+B)/2) - S(A) - S(B)) / ln 4. 0..1, higher is better.
- ``log_likelihood``: sum over measured peaks of measured share x log(predicted share), with the
  predicted shares floored at ``eps``: how probable the candidate's distribution makes the
  measured spectrum. <= 0, higher is better; harsh on intense peaks the candidate cannot make.
"""

from __future__ import annotations

import numpy as np

from casmi.physics import DA, LOW, PPM


def aligned(mz, it, smz, swt, prec: float) -> tuple[np.ndarray, np.ndarray]:
    """(measured intensities, predicted values) on the union of measured and predicted masses."""
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    smz, swt = np.asarray(smz, float), np.asarray(swt, float)
    k = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[k], swt[k]
    ok = (mz >= LOW) & (mz < prec - 0.5)
    mz, it = mz[ok], it[ok] ** 2
    if len(smz):
        u, inv = np.unique(np.round(smz, 2), return_inverse=True)
        bw = np.bincount(inv, weights=swt)
    else:
        u, bw = np.zeros(0), np.zeros(0)
    tol = np.maximum(mz * PPM * 1e-6, DA) + 0.005
    lo = np.searchsorted(u, mz - tol)
    hi = np.searchsorted(u, mz + tol, side="right")
    cw = np.concatenate([[0.0], np.cumsum(bw)])
    pred = cw[hi] - cw[lo]
    used = np.zeros(len(u) + 1, int)
    np.add.at(used, lo, 1)
    np.add.at(used, hi, -1)
    free = np.cumsum(used)[: len(u)] == 0
    return np.concatenate([it, np.zeros(int(free.sum()))]), np.concatenate([pred, bw[free]])


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _weighted(v: np.ndarray) -> np.ndarray:
    s = v.sum()
    if s <= 0:
        return v
    p = v / s
    e = _entropy(p)
    if e < 3:
        p = p ** (0.25 + 0.25 * e)
        p = p / p.sum()
    return p


def entropy_similarity(obs: np.ndarray, pred: np.ndarray) -> float:
    if obs.sum() <= 0 or pred.sum() <= 0:
        return 0.0
    a, b = _weighted(obs), _weighted(pred)
    return float(1 - (2 * _entropy((a + b) / 2) - _entropy(a) - _entropy(b)) / np.log(4))


def log_likelihood(obs: np.ndarray, pred: np.ndarray, eps: float = 1e-3) -> float:
    if obs.sum() <= 0:
        return np.nan
    q = obs / obs.sum()
    p = pred / pred.sum() if pred.sum() > 0 else np.zeros_like(pred)
    return float((q * np.log(np.maximum(p, eps))).sum())

"""Energy-resolved fragmentation as evidence (meta/ideas_plan.md, idea 3).

A molecule measured at several collision energies tells in which order its bonds break: peaks
that appear already at low energy come from the most labile cleavages. For a candidate structure
the fragment enumerator (casmi.fragment) gives every peak the cleavage depth of the simplest
fragment explaining it, so two candidate-specific quantities follow:

* ``ce_order``: rank correlation between a peak's first-appearance collision energy and its
  cleavage depth under the candidate (deeper fragments should need more energy; > 0 is good);
* ``ce_low_share``: share of the lowest-energy spectrum's intensity explained by depth <= 1
  fragments of the candidate (a wrong isomer explains the first cleavages less well).

Spectra are grouped by adduct; the group with the most distinct energies is used.
"""

from __future__ import annotations

import numpy as np


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    # average ranks for ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def energy_groups(adducts, ces) -> tuple[str | None, list[int]]:
    """(adduct, spectrum indices) of the adduct with the most distinct collision energies
    (>= 2 needed, energies known); (None, []) otherwise."""
    best, best_idx = None, []
    for add in sorted(set(adducts)):
        idx = [i for i, (a, c) in enumerate(zip(adducts, ces, strict=True)) if a == add and c >= 0]
        n_levels = len({round(float(ces[i])) for i in idx})
        if n_levels >= 2 and n_levels > len({round(float(ces[i])) for i in best_idx}):
            best, best_idx = add, idx
    return best, best_idx


def energy_levels(adducts, ces) -> int:
    """Number of distinct collision energies in the best adduct group (0 if < 2)."""
    _, idx = energy_groups(adducts, ces)
    return len({round(float(ces[i])) for i in idx}) if idx else 0


def cluster_peaks(spectra, ces, tol: float = 0.01, min_rel: float = 0.02):
    """Merge the peaks of several spectra of one adduct into m/z clusters. Returns
    (mz, first_ce, low_intensity): cluster m/z, lowest energy at which it is present with
    relative intensity >= min_rel, and its relative intensity in the lowest-energy spectrum."""
    rows = []
    for (mz, it), ce in zip(spectra, ces, strict=True):
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        if len(it) == 0 or it.max() <= 0:
            continue
        rel = it / it.max()
        keep = rel >= min_rel
        rows.append(np.column_stack([mz[keep], rel[keep], np.full(keep.sum(), float(ce))]))
    if not rows:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    allp = np.concatenate(rows)
    allp = allp[np.argsort(allp[:, 0], kind="stable")]
    ce_low = min(float(c) for c in ces)
    cmz, cfirst, clow = [], [], []
    start = 0
    for k in range(1, len(allp) + 1):
        if k == len(allp) or allp[k, 0] - allp[k - 1, 0] > tol:
            grp = allp[start:k]
            cmz.append(grp[:, 0].mean())
            cfirst.append(grp[:, 2].min())
            low = grp[grp[:, 2] == ce_low, 1]
            clow.append(float(low.max()) if len(low) else 0.0)
            start = k
    return np.array(cmz), np.array(cfirst), np.array(clow)


def energy_features(fragment, smiles: str, spectra, precursor_mz, adducts, ces) -> dict:
    """``fragment``: casmi.fragment.FragmentScorer (explain()). NaNs when < 2 energies."""
    out = {"ce_order": float("nan"), "ce_low_share": float("nan")}
    add, idx = energy_groups(adducts, ces)
    if add is None:
        return out
    sp = [spectra[i] for i in idx]
    ce = [float(ces[i]) for i in idx]
    pmz = float(np.median([precursor_mz[i] for i in idx]))
    mz, first_ce, low = cluster_peaks(sp, ce)
    keep = mz < pmz - fragment.cfg.precursor_gap
    mz, first_ce, low = mz[keep], first_ce[keep], low[keep]
    if len(mz) == 0:
        return out
    depth, _ = fragment.explain(smiles, mz, pmz, add)
    ok = depth >= 0
    if low.sum() > 0:
        out["ce_low_share"] = float(low[ok & (depth <= 1)].sum() / low.sum())
    if ok.sum() >= 4:
        out["ce_order"] = spearman(first_ce[ok], depth[ok])
    return out

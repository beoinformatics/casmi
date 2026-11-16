"""Spectral library search over the preprocessed train peak index (scripts/build_library.py).

Library spectra are indexed by the exact mass of their labelled structure, so a query (whose
neutral mass comes from precursor m/z + adduct) is compared to every library spectrum of every
structure within the mass window, regardless of the library spectrum's adduct.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def cosine_greedy(mz1, it1, mz2, it2, tol: float = 0.01) -> float:
    """matchms-style greedy cosine: each peak is matched at most once, best products first.
    Intensities should already be transformed (e.g. sqrt). Arrays must be m/z-sorted."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    lo = np.searchsorted(mz2, mz1 - tol, side="left")
    hi = np.searchsorted(mz2, mz1 + tol, side="right")
    n = hi - lo
    if not n.any():
        return 0.0
    i = np.repeat(np.arange(len(mz1)), n)
    j = np.concatenate([np.arange(a, b) for a, b in zip(lo[n > 0], hi[n > 0], strict=True)])
    prod = it1[i] * it2[j]
    if len(i) == len(np.unique(i)) and len(j) == len(np.unique(j)):
        score = prod.sum()  # one-to-one already: no conflicts to resolve
    else:
        order = np.argsort(-prod, kind="stable")
        used1 = np.zeros(len(mz1), bool)
        used2 = np.zeros(len(mz2), bool)
        score = 0.0
        for k in order:
            a, b = i[k], j[k]
            if not used1[a] and not used2[b]:
                used1[a] = used2[b] = True
                score += prod[k]
    return float(score / (np.linalg.norm(it1) * np.linalg.norm(it2)))


META_COLS = [
    "ik14",
    "mass",
    "adduct",
    "ionization_mode",
    "precursor_mz",
    "ingest_lib",
    "start",
    "n",
]


def load_structures(path: str = "artifacts/library", extra: tuple[str, ...] | list[str] = ()):
    """structures.parquet of the main library followed by those of the extra libraries
    (ik14, smiles, std_ik14); the main library's SMILES wins for a shared structure."""
    parts = [pd.read_parquet(Path(x) / "structures.parquet") for x in (path, *extra)]
    return pd.concat(parts, ignore_index=True).drop_duplicates(["ik14", "std_ik14"])


class SpectralLibrary:
    """The train peak index, optionally followed by external libraries in the same layout
    (scripts/build_external_library.py). Rows [0, n_main) are the train spectra, so a mask over
    train rows (scripts/evaluate.py) still applies; extra rows are searchable unless excluded."""

    def __init__(self, path: str = "artifacts/library", extra: tuple[str, ...] | list[str] = ()):
        metas, mzs, its, offset = [], [], [], 0
        for i, x in enumerate((path, *extra)):
            p = Path(x)
            peaks = np.load(p / "peaks.npz")
            meta = pd.read_parquet(p / "meta.parquet")[META_COLS]
            meta["start"] = meta.start.to_numpy() + offset
            meta["extra"] = i > 0
            offset += len(peaks["mz"])
            metas.append(meta)
            mzs.append(peaks["mz"])
            its.append(peaks["intensity"])
            if i == 0:
                self.n_main = len(meta)
        self.mz, self.it = np.concatenate(mzs), np.concatenate(its)
        self.meta = pd.concat(metas, ignore_index=True)
        self.start = self.meta.start.to_numpy()
        self.n = self.meta.n.to_numpy()
        self.mode = self.meta.ionization_mode.to_numpy()
        self.ik14_arr = self.meta.ik14.to_numpy(dtype=object)
        self.mass_arr = self.meta.mass.to_numpy()
        self.src = self.meta.ingest_lib.to_numpy(dtype=object)
        self.is_extra = self.meta.extra.to_numpy()
        self.set_mask(np.ones(len(self.meta), bool))

    def spectrum(self, row: int):
        s, n = self.start[row], self.n[row]
        return self.mz[s : s + n], self.it[s : s + n]

    def set_mask(self, mask: np.ndarray, exclude_extra_ik14=None) -> None:
        """Restrict the searchable library to rows where mask is True (e.g. per condition).
        A mask over the main library only is padded with True for the extra rows;
        ``exclude_extra_ik14`` additionally drops extra rows of those structures (validation:
        a held-out structure's public spectra)."""
        mask = np.asarray(mask, bool)
        if len(mask) == self.n_main and len(self.meta) > self.n_main:
            mask = np.concatenate([mask, np.ones(len(self.meta) - self.n_main, bool)])
        if exclude_extra_ik14:
            mask = mask & ~(
                self.is_extra & pd.Series(self.ik14_arr).isin(exclude_extra_ik14).to_numpy()
            )
        rows = np.flatnonzero(mask & (self.n > 0))
        order = np.argsort(self.mass_arr[rows], kind="stable")
        self.rows = rows[order]
        self.rows_mass = self.mass_arr[self.rows]

    def window_rows(self, mass: float, ppm: float) -> np.ndarray:
        lo, hi = np.searchsorted(self.rows_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return self.rows[lo:hi]

    def score_structures(
        self,
        query_spectra,
        query_modes,
        mass: float,
        ppm: float = 10.0,
        tol: float = 0.01,
        max_per_struct: int = 64,
        seed: int = 0,
    ) -> pd.Series:
        """Per candidate structure (ik14) in the window: mean over query spectra of the best
        cosine against that structure's library spectra of the same ionisation mode."""
        rows = self.window_rows(mass, ppm)
        if len(rows) == 0:
            return pd.Series(dtype=float)
        rng = np.random.default_rng(seed)
        ik = self.ik14_arr[rows]
        out = {}
        for k in np.unique(ik):
            r = rows[ik == k]
            per_q = []
            for (qmz, qit), qmode in zip(query_spectra, query_modes, strict=True):
                rr = r[self.mode[r] == qmode]
                if len(rr) > max_per_struct:
                    rr = rng.choice(rr, size=max_per_struct, replace=False)
                best = max(
                    (cosine_greedy(qmz, qit, *self.spectrum(x), tol) for x in rr), default=np.nan
                )
                per_q.append(best)
            per_q = np.array(per_q, dtype=float)
            out[k] = np.nanmean(per_q) if np.isfinite(per_q).any() else 0.0
        return pd.Series(out).sort_values(ascending=False)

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


PROTON_SWAP = -2.014552  # [f-H]- minus [f+H]+ (two proton masses)

# Charge carrier(s) a fragment keeps, per precursor adduct (ion m/z = neutral piece + carrier):
# NH4+ loses NH3 and HCOOH / HCl leave formate / chloride adducts before fragmentation; Na+ / K+
# mostly stay on the fragment. First entry = the usual case.
_H, _E = 1.007276, 0.000548580
FRAGMENT_CARRIERS = {
    "[M+H]+": (_H,), "[M-H2O+H]+": (_H,), "[M-2H2O+H]+": (_H,), "[M+NH4]+": (_H,),
    "[M+Na]+": (22.989769 - _E, _H), "[M+K]+": (38.963706 - _E, _H),
    "[M-H]-": (-_H,), "[M-H2O-H]-": (-_H,), "[M+CH2O2-H]-": (-_H,),
    "[M+Cl]-": (-_H, 34.968853 + _E),
}  # fmt: skip


def carrier_shifts(adduct_q: str, adduct_r: str, prec_q: float, prec_r: float) -> list[float]:
    """m/z shifts that map reference fragments onto query fragments of the same neutral piece:
    carrier(query) - carrier(reference) over the plausible carriers of both adducts; the
    precursor difference when an adduct is not in the table."""
    cq, cr = FRAGMENT_CARRIERS.get(adduct_q), FRAGMENT_CARRIERS.get(adduct_r)
    if cq is None or cr is None:
        return [float(prec_q - prec_r)]
    return list(dict.fromkeys(round(a - b, 6) for a in cq for b in cr))


def multi_shift_cosine(mz1, it1, mz2, it2, shifts, tol: float = 0.01) -> float:
    """Greedy cosine where a peak of spectrum 1 may match a peak of spectrum 2 at any of the
    m/z shifts (spectrum-2 m/z + shift), still one-to-one, largest products first. For
    cross-polarity matching (28 Nov): shifts {0, proton swap, precursor difference}, because an
    adduct may stay on a fragment (Na+, so the precursor shift applies) or leave before
    fragmentation (Cl-, formate, NH4+: the proton swap applies)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    ii, jj = [], []
    for s in dict.fromkeys(float(x) for x in shifts):  # unique, order kept
        m2 = mz2 + s
        lo = np.searchsorted(m2, mz1 - tol, side="left")
        hi = np.searchsorted(m2, mz1 + tol, side="right")
        n = hi - lo
        if n.any():
            ii.append(np.repeat(np.arange(len(mz1)), n))
            ii_j = [np.arange(a, b) for a, b in zip(lo[n > 0], hi[n > 0], strict=True)]
            jj.append(np.concatenate(ii_j))
    if not ii:
        return 0.0
    i, j = np.concatenate(ii), np.concatenate(jj)
    prod = it1[i] * it2[j]
    used1 = np.zeros(len(mz1), bool)
    used2 = np.zeros(len(mz2), bool)
    score = 0.0
    for k in np.argsort(-prod, kind="stable"):
        a, b = i[k], j[k]
        if not used1[a] and not used2[b]:
            used1[a] = used2[b] = True
            score += prod[k]
    return float(score / (np.linalg.norm(it1) * np.linalg.norm(it2)))


def _entropy_weights(it: np.ndarray) -> np.ndarray:
    """Intensities -> probabilities; low-entropy spectra (S < 3) are flattened by p ** (0.25 +
    0.25 S) (Li et al. 2021, Nat Methods 18:1524, 'weighted' entropy similarity)."""
    p = np.asarray(it, float)
    p = p / p.sum()
    s = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def entropy_similarity(mz1, it1, mz2, it2, tol: float = 0.01, ppm: float = 20.0,
                       sqrt_input: bool = True) -> float:  # fmt: skip
    """Weighted spectral entropy similarity, 1 - (2 S_AB - S_A - S_B) / ln 4, where S_AB is the
    entropy of the 50/50 mixture of both spectra (matched peaks merged). Peaks matched one-to-one,
    largest combined weight first, within max(tol Da, ppm * m/z). ``sqrt_input``: intensities are
    sqrt-transformed (our library index) and are squared back first."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    a = np.asarray(it1, float) ** (2 if sqrt_input else 1)
    b = np.asarray(it2, float) ** (2 if sqrt_input else 1)
    if a.sum() <= 0 or b.sum() <= 0:
        return 0.0
    p, q = _entropy_weights(a), _entropy_weights(b)
    mz1, mz2 = np.asarray(mz1, float), np.asarray(mz2, float)
    t = np.maximum(tol, ppm * 1e-6 * mz1)
    lo = np.searchsorted(mz2, mz1 - t, side="left")
    hi = np.searchsorted(mz2, mz1 + t, side="right")
    n = hi - lo
    mp, mq = p.copy(), q.copy()  # unmatched mass stays in place
    merged = []
    if n.any():
        i = np.repeat(np.arange(len(mz1)), n)
        j = np.concatenate([np.arange(x, y) for x, y in zip(lo[n > 0], hi[n > 0], strict=True)])
        used1, used2 = np.zeros(len(p), bool), np.zeros(len(q), bool)
        for k in np.argsort(-(p[i] + q[j]), kind="stable"):
            x, y = i[k], j[k]
            if not used1[x] and not used2[y]:
                used1[x] = used2[y] = True
                merged.append((p[x] + q[y]) / 2)
                mp[x] = mq[y] = 0.0
    mix = np.concatenate([np.asarray(merged, float), mp / 2, mq / 2])
    s = 1.0 - (2 * _entropy(mix) - _entropy(p) - _entropy(q)) / np.log(4)
    return float(min(max(s, 0.0), 1.0))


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
            if (p / "mz.npy").exists():  # extracted copies of the npz members: memory-mapped
                peaks = {k: np.load(p / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity")}
            else:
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
        if len(mzs) == 1:  # keep a memory map as is (concatenate would copy it into RAM)
            self.mz, self.it = mzs[0], its[0]
        else:
            self.mz, self.it = np.concatenate(mzs), np.concatenate(its)
        self.meta = pd.concat(metas, ignore_index=True)
        self.start = self.meta.start.to_numpy()
        self.n = self.meta.n.to_numpy()
        self.mode = self.meta.ionization_mode.to_numpy()
        self.ik14_arr = self.meta.ik14.to_numpy(dtype=object)
        self.mass_arr = self.meta.mass.to_numpy()
        self.adduct_arr = self.meta.adduct.to_numpy(dtype=object)
        self.prec_arr = self.meta.precursor_mz.to_numpy(float)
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
        collect: list | None = None,
        sim: str = "cosine",
        agg: str = "mean",
        query_adducts=None,
        query_prec=None,
        shift: bool = False,
    ) -> pd.Series:
        """Per candidate structure (ik14) in the window: mean over query spectra of the best
        cosine against that structure's library spectra of the same ionisation mode.
        ``shift`` (7 Dec, needs ``query_adducts`` / ``query_prec``): a reference measured as
        another adduct is also matched with fragment m/z shifted by the carrier difference
        (multi_shift_cosine over {0} + carrier_shifts), and the better of the two counts."""
        rows = self.window_rows(mass, ppm)
        if len(rows) == 0:
            return pd.Series(dtype=float)
        rng = np.random.default_rng(seed)
        ik = self.ik14_arr[rows]
        out = {}
        for k in np.unique(ik):
            r = rows[ik == k]
            per_q = []
            for j, ((qmz, qit), qmode) in enumerate(zip(query_spectra, query_modes, strict=True)):
                rr = r[self.mode[r] == qmode]
                if len(rr) > max_per_struct:
                    rr = rng.choice(rr, size=max_per_struct, replace=False)
                f = entropy_similarity if sim == "entropy" else cosine_greedy
                cs = [f(qmz, qit, *self.spectrum(x), tol) for x in rr]
                if shift and query_adducts is not None and sim != "entropy":
                    aq, pq_ = str(query_adducts[j]), float(query_prec[j])
                    for t, x in enumerate(rr):
                        ar = self.adduct_arr[x]
                        if ar != aq:
                            sh = [0.0, *carrier_shifts(aq, ar, pq_, float(self.prec_arr[x]))]
                            ref = self.spectrum(x)
                            cs[t] = max(cs[t], multi_shift_cosine(qmz, qit, *ref, sh, tol))
                if collect is not None:  # score cache: every (query spectrum, library row) cosine
                    collect.extend((k, j, int(x), c) for x, c in zip(rr, cs, strict=True))
                per_q.append(max(cs, default=np.nan))
            per_q = np.array(per_q, dtype=float)
            if not np.isfinite(per_q).any():
                out[k] = 0.0
            else:  # 28 Nov: "max" = best single pair (entropy_eval: AUC 0.864 -> 0.895, entropy)
                out[k] = np.nanmax(per_q) if agg == "max" else np.nanmean(per_q)
        return pd.Series(out).sort_values(ascending=False)

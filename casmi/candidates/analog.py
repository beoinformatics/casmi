"""Analog propagation: spectral neighbours within +-window Da vote for DB candidates by
structural similarity.

Index: one row per selected library spectrum (<= max_per_struct per structure and ion mode),
rows sorted by (mode, structure mass). Two L2-normalised sparse bin vectors per spectrum:
fragments (m/z) and neutral losses (precursor m/z - m/z). The similarity of a query spectrum to a
library spectrum is max(frag cosine, NL cosine). That's a cheap proxy for the modified cosine:
analogs that differ by a mass shift still share their neutral losses.

Vote: score(c) = sum_a w_a * Tanimoto(c, a) / sum_a w_a, with w_a = sim_a ** power, over the
top-k analog structures a.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from casmi.models.featurize import instrument_family

MODES = ("positive", "negative")


@dataclass(frozen=True)
class AnalogConfig:
    bin_da: float = 0.02
    max_mz: float = 1300.0
    max_per_struct: int = 4  # per structure and ion mode
    window_da: float = 200.0
    top_k: int = 50
    power: float = 4.0
    min_sim: float = 0.3  # ignore weak analogs
    # exact modified-cosine re-scoring of the best proxy rows per query spectrum (0 = proxy only)
    exact_top_rows: int = 0
    exact_tol: float = 0.01
    # comparability of the reference spectrum to the query: similarity is multiplied by
    # (1 - w_inst) when the instrument families differ and by exp(-|dCE| / ce_tau) when both
    # collision energies are known (0 = off); needs an index built with --ce-inst
    w_inst: float = 0.0
    ce_tau: float = 0.0
    # cross-polarity analogs (28 Nov): negative query spectra also search the POSITIVE index rows,
    # fragments shifted by the proton swap (neutral losses as they are); exact re-scoring with
    # library.multi_shift_cosine over {proton swap, precursor difference}; similarities x
    # cross_weight
    cross_polarity: bool = False
    cross_weight: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _bins(values: np.ndarray, cfg: AnalogConfig) -> np.ndarray:
    return np.floor(values / cfg.bin_da).astype(np.int64)


def _vec(idx: np.ndarray, w: np.ndarray, n: int):
    """Sum weights into bins, L2-normalise; returns (unique idx, weights)."""
    ok = (idx >= 0) & (idx < n)
    idx, w = idx[ok], w[ok]
    if idx.size == 0:
        return idx, w
    u, inv = np.unique(idx, return_inverse=True)
    s = np.zeros(len(u), np.float32)
    np.add.at(s, inv, w)
    nrm = np.linalg.norm(s)
    return u, (s / nrm if nrm > 0 else s)


def comparability(fam_rows, ce_rows, fam_q: str, ce_q: float, cfg: AnalogConfig) -> np.ndarray:
    """Multiplicative factor per reference row (see AnalogConfig.w_inst / ce_tau)."""
    f = np.ones(len(fam_rows), np.float32)
    if cfg.w_inst > 0:
        f *= np.where(np.asarray(fam_rows) == fam_q, 1.0, 1.0 - cfg.w_inst).astype(np.float32)
    if cfg.ce_tau > 0 and ce_q is not None and ce_q >= 0:
        ce = np.asarray(ce_rows, np.float32)
        known = ce >= 0
        f[known] *= np.exp(-np.abs(ce[known] - ce_q) / cfg.ce_tau).astype(np.float32)
    return f


def build_index(lib, cfg: AnalogConfig = AnalogConfig(), seed: int = 0, ce=None, fam=None) -> dict:
    """``ce`` / ``fam``: optional per-library-row collision energy (eV, -1 unknown) and
    instrument family (casmi.models.featurize.instrument_family), stored per index row."""
    meta = lib.meta
    ok = np.flatnonzero(lib.n > 0)
    rng = np.random.default_rng(seed)
    key = pd.DataFrame({"row": ok, "ik": meta.ik14.to_numpy()[ok], "mode": lib.mode[ok]})
    key["r"] = rng.random(len(key))
    key = key.sort_values("r").groupby(["ik", "mode"], sort=False).head(cfg.max_per_struct)
    mode_i = key["mode"].map({m: i for i, m in enumerate(MODES)}).fillna(0).astype(int)
    key = key.assign(mode_i=mode_i.to_numpy(), mass=meta.mass.to_numpy()[key.row.to_numpy()])
    key = key.sort_values(["mode_i", "mass"], kind="stable")
    rows = key.row.to_numpy()
    n_bins = int(cfg.max_mz / cfg.bin_da) + 1
    prec = meta.precursor_mz.to_numpy()
    mats = {}
    for name in ("frag", "nl"):
        indptr = [0]
        ind_parts, dat_parts = [], []
        for r in rows:
            mz, it = lib.spectrum(r)
            vals = mz if name == "frag" else prec[r] - mz
            u, w = _vec(
                _bins(np.asarray(vals, np.float64), cfg), np.asarray(it, np.float32), n_bins
            )
            ind_parts.append(u.astype(np.int32))
            dat_parts.append(w.astype(np.float32))
            indptr.append(indptr[-1] + len(u))
        mats[name] = sp.csr_matrix(
            (np.concatenate(dat_parts), np.concatenate(ind_parts), np.array(indptr, np.int64)),
            shape=(len(rows), n_bins),
        )
    return {
        "rows": rows,
        "mode_i": key.mode_i.to_numpy().astype(np.int8),
        "mass": key.mass.to_numpy(),
        "ik14": key.ik.to_numpy(),
        "n_lib_rows": len(meta),
        "n_main": lib.n_main,
        "ce": None if ce is None else np.asarray(ce, np.float32)[rows],
        "fam": None if fam is None else np.asarray(fam, dtype=object)[rows],
        **mats,
    }


def save_index(index: dict, path: str) -> None:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    sp.save_npz(p / "frag.npz", index["frag"])
    sp.save_npz(p / "nl.npz", index["nl"])
    cols = {k: index[k] for k in ("rows", "mode_i", "mass", "ik14")}
    for k in ("ce", "fam"):
        if index.get(k) is not None:
            cols[k] = index[k]
    pd.DataFrame(cols).to_parquet(p / "rows.parquet", index=False)
    (p / "layout.json").write_text(
        json.dumps({"n_lib_rows": int(index["n_lib_rows"]), "n_main": int(index["n_main"])})
    )


class AnalogIndex:
    def __init__(self, path: str, cfg: AnalogConfig = AnalogConfig()):
        p = Path(path)
        self.cfg = cfg
        self.mats = {}
        for name in ("frag", "nl"):
            # inverted index: a query only touches the columns (bins) of its own peaks
            m = sp.load_npz(p / f"{name}.npz").tocsc()
            m.sort_indices()
            self.mats[name] = m
        self.n_bins = m.shape[1]
        r = pd.read_parquet(p / "rows.parquet")
        self.rows, self.mode_i = r.rows.to_numpy(), r.mode_i.to_numpy()
        self.mass, self.ik14 = r.mass.to_numpy(), r.ik14.to_numpy()
        self.ce = r.ce.to_numpy(np.float32) if "ce" in r else None
        self.fam = r.fam.to_numpy(dtype=object) if "fam" in r else None
        lay = p / "layout.json"
        layout = json.loads(lay.read_text()) if lay.exists() else {}
        # rows >= n_main belong to external libraries (SpectralLibrary(extra=...) layout)
        self.n_main = int(layout.get("n_main", self.rows.max() + 1))
        self.n_lib_rows = int(layout.get("n_lib_rows", self.rows.max() + 1))
        self.mass_of_ik: dict[str, float] = dict(zip(self.ik14, self.mass, strict=True))
        # contiguous [start, end) per mode
        self.mode_span = {
            m: (
                int(np.searchsorted(self.mode_i, m, "left")),
                int(np.searchsorted(self.mode_i, m, "right")),
            )
            for m in (0, 1)
        }
        self.allowed = np.ones(len(self.rows), bool)

    def set_mask(self, lib_mask: np.ndarray, exclude_ik14=None) -> None:
        """``lib_mask`` over library rows (e.g. ctx.library): only those spectra may vote. A mask
        over the main (train) library only is padded with True for external-library rows;
        ``exclude_ik14`` additionally silences every spectrum of those structures (validation:
        a held-out structure's public spectra must not vote for it)."""
        lib_mask = np.asarray(lib_mask, bool)
        if len(lib_mask) < self.n_lib_rows:
            lib_mask = np.concatenate([lib_mask, np.ones(self.n_lib_rows - len(lib_mask), bool)])
        allowed = lib_mask[self.rows]
        if exclude_ik14:
            allowed &= ~pd.Series(self.ik14).isin(exclude_ik14).to_numpy()
        self.allowed = allowed

    def _proxy(self, mz, it, p: float, mode: str, mass: float, frag_shift: float = 0.0):
        """Proxy similarity of one query spectrum to every index row within the mass window of
        ``mode``: (lo, scores) with scores aligned to rows[lo:lo + len(scores)]. ``frag_shift`` is
        added to the query's fragment m/z (not to its neutral losses): cross-polarity search."""
        cfg = self.cfg
        mi = MODES.index(mode) if mode in MODES else 0
        a, b = self.mode_span[mi]
        lo = a + int(np.searchsorted(self.mass[a:b], mass - cfg.window_da, "left"))
        hi = a + int(np.searchsorted(self.mass[a:b], mass + cfg.window_da, "right"))
        if hi <= lo or len(mz) == 0:
            return lo, np.zeros(0, np.float32)
        mz = np.asarray(mz, np.float64)
        w = np.asarray(it, np.float32)
        s = np.zeros(hi - lo, np.float32)
        for name, vals in (("frag", mz + frag_shift), ("nl", p - mz)):
            u, q = _vec(_bins(vals, cfg), w, self.n_bins)
            if u.size == 0:
                continue
            mat = self.mats[name]
            rr, cc = [], []
            for j, qj in zip(u, q, strict=True):
                c0, c1 = mat.indptr[j], mat.indptr[j + 1]
                ri = mat.indices[c0:c1]
                x0, x1 = np.searchsorted(ri, lo), np.searchsorted(ri, hi)
                rr.append(ri[x0:x1])
                cc.append(mat.data[c0 + x0 : c0 + x1] * qj)
            if rr:
                r = np.concatenate(rr) - lo
                s = np.maximum(
                    s,
                    np.bincount(r, weights=np.concatenate(cc), minlength=hi - lo).astype(
                        np.float32
                    ),
                )
        s[~self.allowed[lo:hi]] = 0
        return lo, s

    def analogs(
        self, spectra, precursor_mz, modes, mass: float, lib=None, ces=None, instruments=None
    ) -> pd.Series:
        """Best similarity per analog structure (ik14), top_k, sorted descending.

        With ``lib`` (the SpectralLibrary the index was built over) and ``cfg.exact_top_rows``
        > 0, the best proxy rows of each query spectrum are re-scored with the exact modified
        cosine (peak pairs match at equal m/z or shifted by the precursor difference), which
        removes the proxy's false analogs; the proxy still decides the shortlist."""
        cfg = self.cfg
        best: dict[str, float] = {}
        lib_prec = lib.meta.precursor_mz.to_numpy() if lib is not None else None
        weigh = (cfg.w_inst > 0 or cfg.ce_tau > 0) and self.fam is not None
        from casmi.candidates.library import PROTON_SWAP, multi_shift_cosine

        passes = []  # (query index, spectrum, precursor, index mode, fragment shift, cross)
        for qi, ((mz, it), p, m) in enumerate(zip(spectra, precursor_mz, modes, strict=True)):
            passes.append((qi, mz, it, p, m, 0.0, False))
            if cfg.cross_polarity and m == "negative":
                passes.append((qi, mz, it, p, "positive", -PROTON_SWAP, True))
        for qi, mz, it, p, m, fshift, cross in passes:
            lo, s = self._proxy(mz, it, p, m, mass, fshift)
            if not len(s):
                continue
            if weigh:
                fam_q = instrument_family(instruments[qi]) if instruments is not None else "other"
                ce_q = float(ces[qi]) if ces is not None else -1.0
                hi = lo + len(s)
                s = s * comparability(self.fam[lo:hi], self.ce[lo:hi], fam_q, ce_q, cfg)
            keep = np.flatnonzero(s >= cfg.min_sim)
            cap = cfg.exact_top_rows if (lib is not None and cfg.exact_top_rows) else 10 * cfg.top_k
            if len(keep) > cap:  # only the best spectra can make the top-k
                keep = keep[np.argpartition(-s[keep], cap)[:cap]]
            if lib is not None and cfg.exact_top_rows:
                qmz, qit = np.asarray(mz, np.float64), np.asarray(it, np.float32)
                for i in keep:
                    row = self.rows[lo + i]
                    lmz, lit = lib.spectrum(row)
                    if cross:
                        s[i] = multi_shift_cosine(qmz, qit, lmz, lit,
                                                  [PROTON_SWAP, p - lib_prec[row]], cfg.exact_tol)  # fmt: skip  # noqa: E501
                    else:
                        s[i] = modified_cosine(qmz, qit, lmz, lit, p - lib_prec[row], cfg.exact_tol)  # noqa: E501
                if weigh:
                    s[keep] *= comparability(
                        self.fam[lo + keep], self.ce[lo + keep], fam_q, ce_q, cfg
                    )
                keep = keep[s[keep] >= cfg.min_sim]
            if cross:
                s = s * cfg.cross_weight
            for i in keep:
                k = self.ik14[lo + i]
                if s[i] > best.get(k, 0.0):
                    best[k] = float(s[i])
        out = pd.Series(best, dtype=float).sort_values(ascending=False)
        return out.head(cfg.top_k)


def modified_cosine(mz1, it1, mz2, it2, shift: float, tol: float = 0.01) -> float:
    """Greedy cosine in which a peak pair matches at equal m/z *or* when the second spectrum's
    peak shifted by ``shift`` (= precursor1 - precursor2) meets the first; each peak is used at
    most once, best products first (matchms ModifiedCosine semantics). Arrays m/z-sorted,
    intensities already transformed."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    mz1, mz2 = np.asarray(mz1, np.float64), np.asarray(mz2, np.float64)
    it1, it2 = np.asarray(it1, np.float32), np.asarray(it2, np.float32)
    ii, jj = [], []
    shifts = (0.0,) if abs(shift) < tol else (0.0, shift)
    for sh in shifts:
        lo = np.searchsorted(mz2, mz1 - sh - tol, side="left")
        hi = np.searchsorted(mz2, mz1 - sh + tol, side="right")
        n = hi - lo
        if not n.any():
            continue
        ii.append(np.repeat(np.arange(len(mz1)), n))
        jj.append(
            np.concatenate([np.arange(a, b) for a, b in zip(lo[n > 0], hi[n > 0], strict=True)])
        )
    if not ii:
        return 0.0
    i, j = np.concatenate(ii), np.concatenate(jj)
    prod = it1[i] * it2[j]
    order = np.argsort(-prod, kind="stable")
    used1 = np.zeros(len(mz1), bool)
    used2 = np.zeros(len(mz2), bool)
    score = 0.0
    for k in order:
        a, b = i[k], j[k]
        if not used1[a] and not used2[b]:
            used1[a] = used2[b] = True
            score += float(prod[k])
    return float(score / (np.linalg.norm(it1) * np.linalg.norm(it2)))


_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fps(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(_GEN.GetFingerprint(m) if m is not None else None)
    return out


def vote_features(candidate_smiles, analog_sims: pd.Series, analog_smiles, power: float = 4.0):
    """Per candidate: (weighted mean Tanimoto to the analog structures, Tanimoto to the single
    best analog, max Tanimoto over the analogs). Weights are sim ** power; analogs are expected
    sorted by similarity, best first. Zeros when there are no analogs."""
    n = len(candidate_smiles)
    zero = np.zeros(n)
    if n == 0 or len(analog_sims) == 0:
        return zero, zero.copy(), zero.copy()
    afp = _fps(analog_smiles)
    keep = [i for i, f in enumerate(afp) if f is not None]
    if not keep:
        return zero, zero.copy(), zero.copy()
    afp = [afp[i] for i in keep]
    w = analog_sims.to_numpy()[keep] ** power
    cfp = _fps(candidate_smiles)
    valid = [i for i, f in enumerate(cfp) if f is not None]
    vfp = [cfp[i] for i in valid]
    score, top1, tmax = np.zeros(n), np.zeros(n), np.zeros(n)
    for j, (fa, wa) in enumerate(zip(afp, w, strict=True)):
        t = np.array(DataStructs.BulkTanimotoSimilarity(fa, vfp))
        score[valid] += wa * t
        tmax[valid] = np.maximum(tmax[valid], t)
        if j == 0:
            top1[valid] = t
    return score / w.sum(), top1, tmax


def vote(candidate_smiles, analog_sims: pd.Series, analog_smiles, power: float = 4.0):
    """Weighted mean Tanimoto of each candidate to the analog structures."""
    return vote_features(candidate_smiles, analog_sims, analog_smiles, power)[0]

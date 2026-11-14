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

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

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


def build_index(lib, cfg: AnalogConfig = AnalogConfig(), seed: int = 0) -> dict:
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
        **mats,
    }


def save_index(index: dict, path: str) -> None:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    sp.save_npz(p / "frag.npz", index["frag"])
    sp.save_npz(p / "nl.npz", index["nl"])
    pd.DataFrame({k: index[k] for k in ("rows", "mode_i", "mass", "ik14")}).to_parquet(
        p / "rows.parquet", index=False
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
        # contiguous [start, end) per mode
        self.mode_span = {
            m: (
                int(np.searchsorted(self.mode_i, m, "left")),
                int(np.searchsorted(self.mode_i, m, "right")),
            )
            for m in (0, 1)
        }
        self.allowed = np.ones(len(self.rows), bool)

    def set_mask(self, lib_mask: np.ndarray) -> None:
        """lib_mask over library rows (e.g. ctx.library): only those spectra may vote."""
        self.allowed = lib_mask[self.rows]

    def analogs(self, spectra, precursor_mz, modes, mass: float) -> pd.Series:
        """Best similarity per analog structure (ik14), top_k, sorted descending."""
        cfg = self.cfg
        best: dict[str, float] = {}
        for (mz, it), p, m in zip(spectra, precursor_mz, modes, strict=True):
            mi = MODES.index(m) if m in MODES else 0
            a, b = self.mode_span[mi]
            lo = a + int(np.searchsorted(self.mass[a:b], mass - cfg.window_da, "left"))
            hi = a + int(np.searchsorted(self.mass[a:b], mass + cfg.window_da, "right"))
            if hi <= lo or len(mz) == 0:
                continue
            mz = np.asarray(mz, np.float64)
            w = np.asarray(it, np.float32)
            s = np.zeros(hi - lo, np.float32)
            for name, vals in (("frag", mz), ("nl", p - mz)):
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
            keep = np.flatnonzero(s >= cfg.min_sim)
            if len(keep) > 10 * cfg.top_k:  # only the best spectra can make the top-k
                keep = keep[np.argpartition(-s[keep], 10 * cfg.top_k)[: 10 * cfg.top_k]]
            for i in keep:
                k = self.ik14[lo + i]
                if s[i] > best.get(k, 0.0):
                    best[k] = float(s[i])
        out = pd.Series(best, dtype=float).sort_values(ascending=False)
        return out.head(cfg.top_k)


_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fps(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(_GEN.GetFingerprint(m) if m is not None else None)
    return out


def vote(candidate_smiles, analog_sims: pd.Series, analog_smiles, power: float = 4.0):
    """Weighted mean Tanimoto of each candidate to the analog structures."""
    n = len(candidate_smiles)
    if n == 0 or len(analog_sims) == 0:
        return np.zeros(n)
    afp = _fps(analog_smiles)
    keep = [i for i, f in enumerate(afp) if f is not None]
    if not keep:
        return np.zeros(n)
    afp = [afp[i] for i in keep]
    w = analog_sims.to_numpy()[keep] ** power
    cfp = _fps(candidate_smiles)
    score = np.zeros(n)
    for j, (fa, wa) in enumerate(zip(afp, w, strict=True)):
        valid = [i for i, f in enumerate(cfp) if f is not None]
        if j == 0:
            vfp = [cfp[i] for i in valid]
        t = np.array(DataStructs.BulkTanimotoSimilarity(fa, vfp))
        score[valid] += wa * t
    return score / w.sum()

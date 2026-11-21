"""Parquet loading and spectrum preprocessing.

Preprocessing is fully described by ``PreprocessConfig``. Save ``cfg.to_dict()`` (and
``cfg.hash()``) alongside every checkpoint / experiment so results are reproducible.

Data facts (2026-11-14): intensities are max-normalised to 1.0 and m/z are sorted. 91% of train
peaks are < 1% relative intensity. Test spectra have a median of 230 peaks. 25% of train and 34%
of test spectra contain peaks > precursor + 2 Da.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PEAK_COLS = ["ms2_mzs", "ms2_normalized_intensities"]


@dataclass(frozen=True)
class PreprocessConfig:
    min_rel_intensity: float = 0.001  # relative to the spectrum's max, before transform
    max_above_precursor_da: float | None = 2.0  # drop peaks with mz > precursor + this
    mz_min: float = 0.0
    top_n: int | None = 150  # keep the N most intense peaks (after filters)
    transform: str = "sqrt"  # none | sqrt | log1p
    normalize: str | None = "max"  # max | l2 | None (applied after transform)

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:10]


def preprocess(mz, intensity, precursor_mz: float, cfg: PreprocessConfig):
    """Returns (mz, intensity) as float32 arrays, sorted by m/z. May be empty."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(intensity, dtype=np.float64)
    if mz.size == 0:
        return mz.astype(np.float32), it.astype(np.float32)
    keep = (mz >= cfg.mz_min) & (it > 0)
    if cfg.max_above_precursor_da is not None and np.isfinite(precursor_mz):
        keep &= mz <= precursor_mz + cfg.max_above_precursor_da
    mz, it = mz[keep], it[keep]
    if mz.size:
        it = it / it.max()
        keep = it >= cfg.min_rel_intensity
        mz, it = mz[keep], it[keep]
    if cfg.top_n is not None and mz.size > cfg.top_n:
        idx = np.argpartition(-it, cfg.top_n - 1)[: cfg.top_n]
        idx.sort()  # input is m/z-sorted, so sorted indices keep m/z order
        mz, it = mz[idx], it[idx]
    if cfg.transform == "sqrt":
        it = np.sqrt(it)
    elif cfg.transform == "log1p":
        it = np.log1p(it)
    elif cfg.transform != "none":
        raise ValueError(f"unknown transform {cfg.transform!r}")
    if it.size:
        if cfg.normalize == "max":
            it = it / it.max()
        elif cfg.normalize == "l2":
            it = it / np.linalg.norm(it)
        elif cfg.normalize is not None:
            raise ValueError(f"unknown normalize {cfg.normalize!r}")
    order = np.argsort(mz, kind="stable")
    return mz[order].astype(np.float32), it[order].astype(np.float32)


def read_rows(path: str, rows: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Read specific rows (file-order indices) without loading the whole file.

    Only the row groups that contain requested rows are read. The result is in the order
    of ``rows`` and indexed by them.
    """
    rows = np.asarray(rows, dtype=np.int64)
    pf = pq.ParquetFile(path)
    sizes = np.array([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rg = np.searchsorted(starts, rows, side="right") - 1
    parts = []
    for g in np.unique(rg):
        sel = rows[rg == g]
        t = pf.read_row_group(int(g), columns=columns).take(pa.array(sel - starts[g]))
        parts.append(t.to_pandas().set_index(pd.Index(sel)))
    return pd.concat(parts).loc[rows]


def load_test(path: str = "data/raw/test.parquet") -> pd.DataFrame:
    return pd.read_parquet(path)


def preprocess_frame(df: pd.DataFrame, cfg: PreprocessConfig) -> list[tuple]:
    """Preprocess every row of a frame with ms2_mzs / ms2_normalized_intensities / precursor_mz."""
    return [
        preprocess(m, i, p, cfg)
        for m, i, p in zip(df.ms2_mzs, df.ms2_normalized_intensities, df.precursor_mz, strict=True)
    ]


def low_precision(mz, max_share: float = 0.9) -> bool:
    """True if a spectrum's masses are recorded to 1 or 2 decimals (old low-resolution library
    data; ~1.7 % of training spectra, 6.6 % of nplib_holdout, none in enveda / np_holdout). Such
    m/z cannot be matched at 10 ppm; excluded from scoring and training (user, 2026-11-21).
    Tolerant of float32 storage (138.3 is stored as 138.300003)."""
    mz = np.asarray(mz, float)
    if len(mz) < 3:
        return False
    for f in (10.0, 100.0):
        if (np.abs(mz * f - np.round(mz * f)) < 2e-4 * f).mean() > max_share:
            return True
    return False


def low_signal(intensity, min_peaks: int = 50, max_median_share: float = 0.05) -> bool:
    """True for noise-dominated spectra: many peaks of similar height (single-ion counts give the
    'hair-cut' look; user, 2026-11-21). ``intensity`` linear (square library values first)."""
    i = np.asarray(intensity, float)
    if len(i) < min_peaks or i.max() <= 0:
        return False
    return float(np.median(i / i.max())) > max_median_share

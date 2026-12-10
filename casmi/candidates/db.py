"""Mass-window lookup over the mass-sorted candidate DB (scripts/build_db.py).

Only the `mass` column is held in memory (8 bytes/row). Other columns are read on demand from
the parquet row groups that overlap the window.

    db = CandidateDB("artifacts/db/candidates.parquet")
    df = db.query(345.1234, ppm=5)                   # symmetric window
    df = db.query(345.1234, lo_ppm=-3, hi_ppm=7)     # asymmetric: [m(1-3e-6), m(1+7e-6)]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_COLS = [
    "ik14",
    "smiles",
    "formula",
    "mass",
    "n_cids",
    "n_pmid",
    "n_syn",
    "in_pubchem",
    "in_coconut",
    "in_train",
    "coconut_np",
]


META_COLS = ["n_sid", "n_syn", "dep_spectral", "dep_np", "dep_mona", "dep_massbank", "dep_nist_ms"]


class CandidateDB:
    def __init__(
        self,
        path: str,
        columns: list[str] | None = None,
        meta: str | None = "",
        meta_cols: list[str] | None = None,
    ):
        """``meta``: row-aligned metadata parquet (scripts/build_cid_meta.py). The default ""
        attaches ``cid_meta.parquet`` next to ``path`` if it exists; None disables. ``meta_cols``
        restricts the metadata columns loaded (default META_COLS)."""
        self.path = path
        self.pf = pq.ParquetFile(path)
        self.columns = columns or [c for c in DEFAULT_COLS if c in self.pf.schema_arrow.names]
        self.mass = self.pf.read(columns=["mass"]).column(0).to_numpy()
        if np.any(np.diff(self.mass) < 0):
            raise ValueError(f"{path} is not sorted by mass")
        sizes = [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.num_row_groups)]
        self.rg_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self._cache: dict[int, pa.Table] = {}
        self.keep: np.ndarray | None = None
        self.meta: dict[str, np.ndarray] = {}
        if meta == "":
            cand = Path(path).with_name("cid_meta.parquet")
            meta = str(cand) if cand.exists() else None
        if meta:
            mf = pq.ParquetFile(meta)
            want = META_COLS if meta_cols is None else meta_cols  # 90M DB: only the counts
            cols = [c for c in want if c in mf.schema_arrow.names]
            t = mf.read(columns=cols)
            if t.num_rows != len(self.mass):
                raise ValueError(f"{meta} has {t.num_rows} rows, DB has {len(self.mass)}")
            self.meta = {c: t.column(c).to_numpy() for c in cols}

    def __len__(self) -> int:
        return len(self.mass)

    def window(
        self,
        mass: float,
        ppm: float | None = None,
        lo_ppm: float | None = None,
        hi_ppm: float | None = None,
    ) -> tuple[int, int]:
        lo_ppm = -ppm if lo_ppm is None else lo_ppm
        hi_ppm = ppm if hi_ppm is None else hi_ppm
        lo, hi = np.searchsorted(
            self.mass, [mass * (1 + lo_ppm * 1e-6), mass * (1 + hi_ppm * 1e-6)], side="left"
        )
        return int(lo), int(hi)

    def _group(self, g: int) -> pa.Table:
        t = self._cache.get(g)
        if t is None:
            if len(self._cache) > 64:
                self._cache.clear()
            t = self.pf.read_row_group(g, columns=self.columns)
            self._cache[g] = t
        return t

    def rows(self, lo: int, hi: int) -> pd.DataFrame:
        if hi <= lo:
            return pd.DataFrame(columns=self.columns)
        g0 = int(np.searchsorted(self.rg_start, lo, side="right") - 1)
        g1 = int(np.searchsorted(self.rg_start, hi - 1, side="right") - 1)
        parts = []
        for g in range(g0, g1 + 1):
            a = max(lo, self.rg_start[g]) - self.rg_start[g]
            b = min(hi, self.rg_start[g + 1]) - self.rg_start[g]
            parts.append(self._group(g).slice(a, b - a))
        df = pa.concat_tables(parts).to_pandas()
        df.index = pd.RangeIndex(lo, hi)
        for c, arr in self.meta.items():
            df[c] = arr[lo:hi]
        if self.keep is not None:  # index labels stay row positions (fingerprint alignment)
            df = df[self.keep[lo:hi]]
        return df

    def restrict(self, flags: list[str]) -> int:
        """Keep only rows where any of the boolean DB columns ``flags`` is true (e.g.
        ``["in_train", "in_coconut"]``); returns the number of rows kept."""
        t = self.pf.read(columns=flags).to_pandas()
        self.keep = t.any(axis=1).to_numpy()
        return int(self.keep.sum())

    def query(
        self,
        mass: float,
        ppm: float | None = 5.0,
        lo_ppm: float | None = None,
        hi_ppm: float | None = None,
    ) -> pd.DataFrame:
        return self.rows(*self.window(mass, ppm, lo_ppm, hi_ppm))

    def count(self, mass: float, ppm: float | None = 5.0, lo_ppm=None, hi_ppm=None) -> int:
        lo, hi = self.window(mass, ppm, lo_ppm, hi_ppm)
        return hi - lo if self.keep is None else int(self.keep[lo:hi].sum())

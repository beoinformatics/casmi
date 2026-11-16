"""Chunked, zstd-compressed fingerprint store aligned with the candidate DB's row order.

Morgan-2048 bits are about 2 % dense, so a packed (N, 256) uint8 array compresses 4.8x with
zstd. The store keeps one compressed chunk per DB row group (65,536 rows -> about 3.5 MB), so a
mass-window query touches one or two chunks (about 10 ms each to decompress). For the 90M-row
full-PubChem DB that is 4.8 GB instead of a 23 GB .npy.

    fp = load_fp("artifacts/db_full/fp_morgan2_2048_zst")   # directory  -> ChunkedFP
    fp = load_fp("artifacts/db/fp_morgan2_2048.npy")        # .npy       -> memmap ndarray
    fp[np.array([5, 6, 1_000_000])]                          # (3, 256) uint8, either way

Layout: <dir>/data.bin (chunks back to back), <dir>/index.npz (byte_start, row_start per chunk)
and <dir>/meta.json (fingerprint config, n_rows, n_bytes per row).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa

CODEC = "zstd"


class ChunkedFP:
    def __init__(self, path: str | Path, cache_chunks: int = 8):
        self.dir = Path(path)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.n_rows, self.n_bytes = int(meta["rows"]), int(meta["n_bytes"])
        self.config = meta.get("config", {})
        idx = np.load(self.dir / "index.npz")
        self.byte_start = idx["byte_start"]  # (n_chunks + 1,)
        self.row_start = idx["row_start"]  # (n_chunks + 1,)
        self.f = (self.dir / "data.bin").open("rb")
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_n = cache_chunks

    def __len__(self) -> int:
        return self.n_rows

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_rows, self.n_bytes

    def chunk(self, c: int) -> np.ndarray:
        a = self._cache.get(c)
        if a is not None:
            self._cache.move_to_end(c)
            return a
        n = int(self.row_start[c + 1] - self.row_start[c])
        self.f.seek(int(self.byte_start[c]))
        raw = self.f.read(int(self.byte_start[c + 1] - self.byte_start[c]))
        buf = pa.decompress(raw, decompressed_size=n * self.n_bytes, codec=CODEC)
        a = np.frombuffer(buf, np.uint8).reshape(n, self.n_bytes)
        self._cache[c] = a
        if len(self._cache) > self._cache_n:
            self._cache.popitem(last=False)
        return a

    def rows(self, lo: int, hi: int) -> np.ndarray:
        """Contiguous rows [lo, hi)."""
        if hi <= lo:
            return np.zeros((0, self.n_bytes), np.uint8)
        c0 = int(np.searchsorted(self.row_start, lo, side="right") - 1)
        c1 = int(np.searchsorted(self.row_start, hi - 1, side="right") - 1)
        parts = []
        for c in range(c0, c1 + 1):
            s = int(self.row_start[c])
            parts.append(self.chunk(c)[max(lo, s) - s : min(hi, int(self.row_start[c + 1])) - s])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def __getitem__(self, idx) -> np.ndarray:
        if isinstance(idx, slice):
            lo, hi, step = idx.indices(self.n_rows)
            return self.rows(lo, hi)[::step]
        idx = np.asarray(idx)
        if idx.ndim == 0:
            return self.rows(int(idx), int(idx) + 1)[0]
        if len(idx) == 0:
            return np.zeros((0, self.n_bytes), np.uint8)
        lo, hi = int(idx.min()), int(idx.max()) + 1
        if hi - lo <= 4 * len(idx) + 1024:  # dense enough: one contiguous read
            return self.rows(lo, hi)[idx - lo]
        out = np.empty((len(idx), self.n_bytes), np.uint8)
        cs = np.searchsorted(self.row_start, idx, side="right") - 1
        for c in np.unique(cs):
            m = cs == c
            out[m] = self.chunk(int(c))[idx[m] - int(self.row_start[c])]
        return out


class ChunkedFPWriter:
    """Append chunks in row order; ``close()`` writes the index."""

    def __init__(self, path: str | Path, n_bytes: int, config: dict | None = None):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f = (self.dir / "data.bin").open("wb")
        self.n_bytes, self.config = n_bytes, config or {}
        self.byte_start, self.row_start = [0], [0]

    def write_compressed(self, raw: bytes, n_rows: int) -> None:
        self.f.write(raw)
        self.byte_start.append(self.byte_start[-1] + len(raw))
        self.row_start.append(self.row_start[-1] + n_rows)

    def write(self, fp: np.ndarray) -> None:
        fp = np.ascontiguousarray(fp, dtype=np.uint8)
        assert fp.ndim == 2 and fp.shape[1] == self.n_bytes
        self.write_compressed(compress(fp), len(fp))

    def close(self) -> None:
        self.f.close()
        np.savez(
            self.dir / "index.npz",
            byte_start=np.asarray(self.byte_start, np.int64),
            row_start=np.asarray(self.row_start, np.int64),
        )
        (self.dir / "meta.json").write_text(
            json.dumps(
                {
                    "rows": self.row_start[-1],
                    "n_bytes": self.n_bytes,
                    "codec": CODEC,
                    "config": self.config,
                }
            )
        )


def compress(fp: np.ndarray) -> bytes:
    return pa.compress(np.ascontiguousarray(fp, np.uint8).tobytes(), codec=CODEC).to_pybytes()


def load_fp(path: str | Path):
    """Chunked store (directory) or a packed .npy (memory-mapped); both index like an array."""
    p = Path(path)
    if p.is_dir():
        return ChunkedFP(p)
    return np.load(p, mmap_mode="r")


def fp_path(db_dir: str | Path, stem: str = "fp_morgan2_2048") -> Path:
    """The fingerprint store next to a DB: the chunked directory if present, else the .npy."""
    d = Path(db_dir)
    for cand in (d / f"{stem}_zst", d / f"{stem}.npy"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no {stem} fingerprints in {d}")


__all__ = ["ChunkedFP", "ChunkedFPWriter", "load_fp", "fp_path", "compress"]

"""Precomputed molecule tensors (graph + single-cleavage fragments) for every candidate-DB row.

``peakatom.mol_tensors`` costs ~2 ms per molecule; training draws thousands of molecules per step
from the 2.84M-row DB, so data workers were the bottleneck. The store holds the same tensors for
all rows, memory-mapped and shared by all workers (a lookup is a few slices).

Layout: ``<dir>/chunk_<k>/`` per CHUNK rows (resumable: finished chunks are skipped), each with
  valid (R,) bool; atom_off / edge_off / frag_off / mem_off (R + 1,) int64 offsets;
  x (A, N_ATOM_FEAT) int8 (one-hot + formal charge, exact); edges (E, 3) int16;
  mass (F,) float32 (~7e-5 Da resolution at 1,200 Da, far below the 3 mDa tolerance);
  depth (F,) int8; mem (M,) uint8 = per molecule np.packbits((F_i, n_i) membership, axis=1).

    python -m casmi.models.molstore --out artifacts/molstore --workers 10
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import OrderedDict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CHUNK = 20_000
MAX_OPEN_CHUNKS = 64  # per process (~640 memmaps / file descriptors)
_SMILES = None


def _encode(rows: range, max_frags: int, select: str | None = None, depth: int = 1) -> dict:
    from casmi.models.peakatom import mol_tensors
    from casmi.models.propensity import N_ATOM_FEAT

    valid, xs, es, ms, ds, mem, lw = [], [], [], [], [], [], []
    off = {k: [0] for k in ("atom", "edge", "frag", "mem")}
    for r in rows:
        m = mol_tensors(_SMILES(r), max_frags, select, depth)
        valid.append(m is not None)
        if m is not None:
            xs.append(m["x"].astype(np.int8))
            es.append(m["edges"])
            ms.append(m["mass"].astype(np.float32))
            ds.append(m["depth"])
            if "logw" in m:
                lw.append(m["logw"].astype(np.float32))
            mem.append(np.packbits(m["mem"], axis=1).ravel())
        n = (m["x"].shape[0], len(m["edges"]), len(m["mass"]), mem[-1].size) if m else (0,) * 4
        for k, v in zip(off, n, strict=True):
            off[k].append(off[k][-1] + v)
    cat = lambda a, shape, dt: np.concatenate(a) if a else np.zeros(shape, dt)  # noqa: E731
    return {
        "valid": np.array(valid, bool),
        **{f"{k}_off": np.array(v, np.int64) for k, v in off.items()},
        "x": cat(xs, (0, N_ATOM_FEAT), np.int8),
        "edges": cat(es, (0, 3), np.int16),
        "mass": cat(ms, (0,), np.float32),
        "depth": cat(ds, (0,), np.int8),
        "mem": cat(mem, (0,), np.uint8),
        **({"logw": cat(lw, (0,), np.float32)} if select else {}),
    }


def _worker(args):
    k, lo, hi, out, max_frags, select, depth = args
    d = Path(out) / f"chunk_{k:04d}"
    if (d / "done").exists():
        return k, 0.0
    t = time.time()
    arrs = _encode(range(lo, hi), max_frags, select, depth)
    tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")  # per process: concurrent builders are safe
    tmp.mkdir(parents=True, exist_ok=True)
    for name, a in arrs.items():
        np.save(tmp / f"{name}.npy", a)
    (tmp / "done").write_text("ok")
    try:
        os.replace(tmp, d)  # atomic; another builder may have finished this chunk first
    except OSError:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return k, time.time() - t


def smiles_store(db: str):
    """SMILES by DB row from one bytes buffer + offsets (fork-friendly)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    col = pq.read_table(db, columns=["smiles"]).column(0).cast(pa.large_string()).combine_chunks()
    _, off, data = col.buffers()
    off = np.frombuffer(off, np.int64)[col.offset : col.offset + len(col) + 1].copy()
    data = np.frombuffer(data, np.uint8).copy()
    return lambda i: data[off[i] : off[i + 1]].tobytes().decode()


def build(
    db: str,
    out: str,
    workers: int = 0,
    max_frags: int = 128,
    limit: int = 0,
    select=None,
    depth: int = 1,
    heavy_first: bool = False,
) -> None:
    """``select``: bond-barrier path prefix for physics-ranked fragments (peakatom.mol_tensors).
    ``heavy_first``: the DB is sorted by mass, so the last chunks (heaviest molecules) take far
    longest at depth 2; start them first (user, 2026-11-24: other chunks may arrive by upload
    meanwhile; finished chunks are skipped)."""
    global _SMILES
    import pyarrow.parquet as pq

    _SMILES = smiles_store(db)
    n = limit or pq.ParquetFile(db).metadata.num_rows
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [
        (k, lo, min(lo + CHUNK, n), out, max_frags, select, depth)
        for k, lo in enumerate(range(0, n, CHUNK))
    ]
    if heavy_first:
        jobs = jobs[::-1]
    t0, done = time.time(), 0
    with Pool(workers or os.cpu_count()) as pool:  # fork: workers inherit _SMILES
        for _ in pool.imap_unordered(_worker, jobs):
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"molstore {done}/{len(jobs)} chunks ({time.time() - t0:.0f}s)", flush=True)
    (Path(out) / "info.json").write_text(
        json.dumps(
            {
                "rows": n,
                "chunk": CHUNK,
                "max_frags": max_frags,
                "db": db,
                "select": select,
                "depth": depth,
            }
        )
    )


class MolStore:
    """Read side: ``get(row)`` -> the dict ``peakatom.mol_tensors`` returns, or None."""

    def __init__(self, path: str, fallback=None, select=None, depth: int = 1, max_frags: int = 128):
        """``fallback``: row -> SMILES, used (computed on the fly) for rows outside the store.
        ``select`` must match the store's build (fragment selection)."""
        self.path, self.fallback = Path(path), fallback
        info = json.loads((self.path / "info.json").read_text())
        if bool(info.get("select")) != bool(select):
            raise ValueError(f"molstore {path}: built with select={info.get('select')}")
        if int(info.get("depth", 1)) != depth or int(info.get("max_frags", 128)) != max_frags:
            raise ValueError(
                f"molstore {path}: built with depth {info.get('depth', 1)}, "
                f"max_frags {info.get('max_frags')}; wanted {depth}, {max_frags}"
            )
        self.select, self.depth, self.max_frags = select, depth, max_frags
        self.chunk, self.rows = info["chunk"], info["rows"]
        self._c: OrderedDict = OrderedDict()
        try:  # each open chunk holds ~10 memmaps (file descriptors); lift the soft limit
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        except (ImportError, ValueError, OSError):
            pass

    def _chunk(self, k: int) -> dict:
        c = self._c.get(k)
        if c is None:
            d = self.path / f"chunk_{k:04d}"
            c = {p.stem: np.load(p, mmap_mode="r") for p in d.glob("*.npy")}
            self._c[k] = c
            if len(self._c) > MAX_OPEN_CHUNKS:  # least recently used chunk: its memmaps close
                self._c.popitem(last=False)
        else:
            self._c.move_to_end(k)
        return c

    def get(self, row: int):
        k, i = divmod(int(row), self.chunk)
        c = self._chunk(k)
        if "valid" not in c or i >= len(c["valid"]):
            if self.fallback is None:
                raise KeyError(f"row {row} not in {self.path}")
            from casmi.models.peakatom import mol_tensors

            return mol_tensors(self.fallback(int(row)), self.max_frags, self.select, self.depth)
        if not c["valid"][i]:
            return None
        a0, a1 = c["atom_off"][i], c["atom_off"][i + 1]
        e0, e1 = c["edge_off"][i], c["edge_off"][i + 1]
        f0, f1 = c["frag_off"][i], c["frag_off"][i + 1]
        m0, m1 = c["mem_off"][i], c["mem_off"][i + 1]
        n, f = a1 - a0, f1 - f0
        mem = np.unpackbits(np.asarray(c["mem"][m0:m1]).reshape(f, -1), axis=1)[:, :n]
        return {
            "x": np.asarray(c["x"][a0:a1], np.float32),
            "edges": np.asarray(c["edges"][e0:e1]),
            "mem": mem.astype(bool),
            "mass": np.asarray(c["mass"][f0:f1], np.float64),
            "depth": np.asarray(c["depth"][f0:f1]),
            **({"logw": np.asarray(c["logw"][f0:f1], np.float32)} if "logw" in c else {}),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--out", default="artifacts/molstore")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (tests)")
    ap.add_argument("--max-frags", type=int, default=128)
    ap.add_argument("--depth", type=int, default=1, choices=(1, 2))
    ap.add_argument("--select", default="", help="bond-barrier prefix: physics-weight selection")
    ap.add_argument("--heavy-first", action="store_true")
    a = ap.parse_args()
    build(
        a.db, a.out, a.workers, a.max_frags, limit=a.limit, select=a.select or None,
        depth=a.depth, heavy_first=a.heavy_first,
    )  # fmt: skip


if __name__ == "__main__":
    main()

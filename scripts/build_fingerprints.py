"""Morgan fingerprints for every candidate-DB structure, aligned with DB row order.

    python scripts/build_fingerprints.py                     # -> artifacts/db/fp_morgan2_2048.npy
    python scripts/build_fingerprints.py --db artifacts/db_full/candidates.parquet --chunked
        # -> artifacts/db_full/fp_morgan2_2048_zst/ (casmi.candidates.fpstore.ChunkedFP; one zstd
        #    chunk per DB row group, 4.8x smaller than the .npy; 90M rows in ~40 min on 6 cores)

Unparsable SMILES get an all-zero row (the .npy mode also lists them in fp_morgan2_2048_bad.npy).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from casmi.candidates.fpstore import ChunkedFPWriter, compress
from casmi.models import featurize as F

CFG = F.FingerprintConfig()
_PF = {}


def _chunk(smiles: list[str]) -> np.ndarray:
    out = np.zeros((len(smiles), CFG.n_bits // 8), np.uint8)
    for i, s in enumerate(smiles):
        fp = F.fingerprint(s, CFG)
        if fp is not None:
            out[i] = fp
    return out


def _row_group(job: tuple[str, int]) -> tuple[int, bytes, int, int]:
    """One DB row group -> (index, zstd bytes, n_rows, n_unparsable); the ParquetFile is opened
    once per worker."""
    path, g = job
    pf = _PF.get(path)
    if pf is None:
        pf = _PF[path] = pq.ParquetFile(path)
    smiles = pf.read_row_group(g, columns=["smiles"]).column(0).to_pylist()
    fp = _chunk(smiles)
    return g, compress(fp), len(fp), int((fp.sum(axis=1) == 0).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunked", action="store_true", help="write the zstd chunk store")
    ap.add_argument("--max-groups", type=int, default=0, help="first N row groups only (test)")
    args = ap.parse_args()
    t0 = time.time()
    stem = Path(args.db).with_name(f"fp_morgan{CFG.radius}_{CFG.n_bits}")
    if args.chunked:
        pf = pq.ParquetFile(args.db)
        n_groups = pf.num_row_groups if not args.max_groups else args.max_groups
        total = sum(pf.metadata.row_group(i).num_rows for i in range(n_groups))
        out = Path(f"{stem}_zst")
        w = ChunkedFPWriter(out, CFG.n_bits // 8, CFG.to_dict())
        done = bad = 0
        with Pool(args.workers) as pool:
            for g, raw, n, nb in pool.imap(_row_group, [(args.db, i) for i in range(n_groups)]):
                w.write_compressed(raw, n)
                done += n
                bad += nb
                if g % 50 == 0 or g == n_groups - 1:
                    dt = time.time() - t0
                    print(
                        f"group {g + 1}/{n_groups}: {done:,}/{total:,} rows, {bad} unparsable, "
                        f"{w.byte_start[-1] / 1e9:.2f} GB, {dt:.0f}s, "
                        f"eta {dt / done * (total - done) / 60:.0f} min",
                        flush=True,
                    )
        w.close()
        gb = w.byte_start[-1] / 1e9
        print(f"{done:,} fingerprints -> {out} ({gb:.2f} GB, {time.time() - t0:.0f}s)")
        return
    smiles = pq.read_table(args.db, columns=["smiles"]).column(0).to_pylist()
    chunks = [smiles[i : i + 20_000] for i in range(0, len(smiles), 20_000)]
    with Pool(args.workers) as pool:
        parts = pool.map(_chunk, chunks)
    fp = np.concatenate(parts)
    bad = np.flatnonzero(fp.sum(axis=1) == 0)
    np.save(f"{stem}.npy", fp)
    np.save(f"{stem}_bad.npy", bad)
    Path(f"{stem}.json").write_text(json.dumps({"config": CFG.to_dict(), "rows": len(fp)}))
    print(f"{len(fp):,} fingerprints, {len(bad)} empty/unparsable, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

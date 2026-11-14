"""Morgan fingerprints for every candidate-DB structure, aligned with DB row order.

    python scripts/build_fingerprints.py   # -> artifacts/db/fp_morgan2_2048.npy (N, 256) uint8

Unparsable SMILES get an all-zero row (and are listed in fp_morgan2_2048_bad.npy).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from casmi.models import featurize as F

CFG = F.FingerprintConfig()


def _chunk(smiles: list[str]) -> np.ndarray:
    out = np.zeros((len(smiles), CFG.n_bits // 8), np.uint8)
    for i, s in enumerate(smiles):
        fp = F.fingerprint(s, CFG)
        if fp is not None:
            out[i] = fp
        else:
            out[i, 0] = 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    smiles = pq.read_table(args.db, columns=["smiles"]).column(0).to_pylist()
    chunks = [smiles[i : i + 20_000] for i in range(0, len(smiles), 20_000)]
    with Pool(args.workers) as pool:
        parts = pool.map(_chunk, chunks)
    fp = np.concatenate(parts)
    bad = np.flatnonzero(fp.sum(axis=1) == 0)
    stem = Path(args.db).with_name(f"fp_morgan{CFG.radius}_{CFG.n_bits}")
    np.save(f"{stem}.npy", fp)
    np.save(f"{stem}_bad.npy", bad)
    Path(f"{stem}.json").write_text(json.dumps({"config": CFG.to_dict(), "rows": len(fp)}))
    print(f"{len(fp):,} fingerprints, {len(bad)} empty/unparsable, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

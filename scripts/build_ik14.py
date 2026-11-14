"""Recompute metric-identical InChIKey14 for every unique train SMILES.

Writes artifacts/train_ik14.parquet with columns normalized_smiles, ik14 (metric), mass, formula.

    python scripts/build_ik14.py --workers 10
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from casmi import chem


def _one(smi: str):
    return smi, chem.inchikey14(smi), chem.monoisotopic_mass(smi), chem.formula(smi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--out", default="artifacts/train_ik14.parquet")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    smis = pq.read_table(args.train, columns=["normalized_smiles"]).column(0).unique().to_pylist()
    smis = [s for s in smis if s]
    print(f"{len(smis)} unique SMILES", flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(_one, smis, chunksize=500)
    df = pd.DataFrame(rows, columns=["normalized_smiles", "ik14", "mass", "formula"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"done in {time.time() - t0:.0f}s; unparsable: {df.ik14.isna().sum()}", flush=True)


if __name__ == "__main__":
    main()

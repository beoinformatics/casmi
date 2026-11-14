"""Preprocess every train spectrum into a flat peak index (CSR layout) for library search.

    python scripts/build_library.py   # -> artifacts/library/{peaks.npz,meta,structures,config}

meta.parquet: one row per train row (file order) with ik14 (metric), mass (structure), adduct,
ionization_mode, precursor_mz, start, n (offsets into the peak arrays).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from casmi import io, splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--out", default="artifacts/library")
    args = ap.parse_args()
    cfg = io.PreprocessConfig()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    pf = pq.ParquetFile(args.train)
    mz_parts, it_parts, counts = [], [], []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=[*io.PEAK_COLS, "precursor_mz"]).to_pandas()
        for m, i in io.preprocess_frame(t, cfg):
            mz_parts.append(m)
            it_parts.append(i)
            counts.append(len(m))
        print(f"row group {g + 1}/{pf.num_row_groups} ({time.time() - t0:.0f}s)", flush=True)
    counts = np.array(counts, dtype=np.int64)
    assert len(counts) == len(rows)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "peaks.npz", mz=np.concatenate(mz_parts), intensity=np.concatenate(it_parts))
    meta = rows[["ik14", "mass", "adduct", "ionization_mode", "precursor_mz", "ingest_lib"]].copy()
    meta["start"], meta["n"] = start, counts
    meta.to_parquet(out / "meta.parquet", index=False)
    st = rows[["ik14", "normalized_smiles"]].copy()
    st["std_ik14"] = pq.read_table(args.train, columns=["inchikey14"]).column(0).to_numpy()
    st = st.drop_duplicates(["ik14", "std_ik14"]).rename(columns={"normalized_smiles": "smiles"})
    st.to_parquet(out / "structures.parquet", index=False)
    (out / "config.json").write_text(
        json.dumps({"preprocess": cfg.to_dict(), "hash": cfg.hash()}, indent=2)
    )
    print(f"{len(rows):,} spectra, {counts.sum():,} peaks, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

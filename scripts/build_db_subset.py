"""A small candidate DB cut from the 90M full DB by a row mask (user, 2026-11-25: filter once,
ship only what the notebook uses, instead of loading 90M rows on Kaggle to drop most of them).

    python scripts/build_db_subset.py --mask artifacts/models/pool_026k/mask_bits.npy \
        --out artifacts/db_np

Writes candidates.parquet (mass-sorted like the source), cid_meta.parquet and
fp_morgan2_2048.npy (+ .json, empty _bad.npy), row-aligned: a drop-in for cfg "db".
The mask is a bool .npy or np.packbits of one over the source rows.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.candidates.fpstore import load_fp

ROW_GROUP = 65_536


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/db_full")
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cand, meta = (
        pq.ParquetFile(src / "candidates.parquet"),
        pq.ParquetFile(src / "cid_meta.parquet"),
    )
    n = cand.metadata.num_rows
    m = np.load(a.mask)
    if m.dtype == np.uint8 and len(m) == (n + 7) // 8:
        m = np.unpackbits(m)[:n]
    m = m.astype(bool)
    if len(m) != n:
        raise ValueError(f"mask {len(m):,} rows vs DB {n:,}")
    idx = np.flatnonzero(m)
    print(f"{len(idx):,} of {n:,} rows kept", flush=True)

    wc = wm = None
    start = 0
    for g in range(cand.num_row_groups):
        t = cand.read_row_group(g)
        t = t.drop([c for c in t.column_names if c.startswith("__")])
        tm = meta.read_row_group(g)
        sel = np.flatnonzero(m[start : start + t.num_rows])
        start += t.num_rows
        if not len(sel):
            continue
        t, tm = t.take(pa.array(sel)), tm.take(pa.array(sel))
        wc = wc or pq.ParquetWriter(out / "candidates.parquet", t.schema)
        wm = wm or pq.ParquetWriter(out / "cid_meta.parquet", tm.schema)
        wc.write_table(t, row_group_size=ROW_GROUP)
        wm.write_table(tm)
    wc.close()
    wm.close()

    fp = load_fp(src / "fp_morgan2_2048_zst")
    sub = np.lib.format.open_memmap(
        out / "fp_morgan2_2048.npy", mode="w+", dtype=np.uint8, shape=(len(idx), fp.shape[1])
    )
    for s in range(0, len(idx), 1 << 18):
        sub[s : s + (1 << 18)] = fp[idx[s : s + (1 << 18)]]
    sub.flush()
    cfg = dict(getattr(fp, "config", {}) or {})
    cfg["rows"] = int(len(idx))
    (out / "fp_morgan2_2048.json").write_text(json.dumps(cfg))
    np.save(out / "fp_morgan2_2048_bad.npy", np.zeros(0, np.int64))
    if Path("artifacts/db/source_ik14.parquet").exists():
        shutil.copy("artifacts/db/source_ik14.parquet", out / "source_ik14.parquet")
    (out / "subset.json").write_text(
        json.dumps({"src": str(src), "mask": a.mask, "rows": int(len(idx))}, indent=1)
    )
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()

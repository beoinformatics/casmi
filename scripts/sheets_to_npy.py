"""Flat, memory-mappable copy of artifacts/sheets/sheets.parquet (the parquet expands to ~5 GB
of Python lists; the gate and the Kaggle kernel load the arrays lazily instead):
ik14.npy (U14), p_off.npy / r_off.npy (int64 offsets), p_val.npy (int32 composition ids),
r_val.npy (int16 flattened (parent, child) piece indices). SheetStore prefers these when present.

    python scripts/sheets_to_npy.py [--dir artifacts/sheets]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="artifacts/sheets")
    a = ap.parse_args()
    d = Path(a.dir)
    pf = pq.ParquetFile(d / "sheets.parquet")
    n_rows, n_p, n_r = 0, 0, 0
    for g in range(pf.num_row_groups):  # pass 1: sizes
        t = pf.read_row_group(g, columns=["pieces", "pairs"])
        n_rows += t.num_rows
        n_p += len(t.column("pieces").combine_chunks().values)
        n_r += len(t.column("pairs").combine_chunks().values)
    print(f"rows {n_rows:,}, piece entries {n_p:,}, pair entries {n_r:,}", flush=True)
    ik = np.empty(n_rows, dtype="U14")
    p_off = np.lib.format.open_memmap(d / "p_off.npy", "w+", np.int64, (n_rows + 1,))
    r_off = np.lib.format.open_memmap(d / "r_off.npy", "w+", np.int64, (n_rows + 1,))
    p_val = np.lib.format.open_memmap(d / "p_val.npy", "w+", np.int32, (n_p,))
    r_val = np.lib.format.open_memmap(d / "r_val.npy", "w+", np.int16, (n_r,))
    p_off[0] = r_off[0] = 0
    i, jp, jr = 0, 0, 0
    for g in range(pf.num_row_groups):  # pass 2: fill
        t = pf.read_row_group(g)
        n = t.num_rows
        ik[i : i + n] = t.column("ik14").to_numpy(zero_copy_only=False)
        pc, pr = t.column("pieces").combine_chunks(), t.column("pairs").combine_chunks()
        po, ro = np.asarray(pc.offsets), np.asarray(pr.offsets)
        pv, rv = np.asarray(pc.values), np.asarray(pr.values)
        assert rv.max(initial=0) < 32768
        p_off[i + 1 : i + n + 1] = jp + po[1:]
        r_off[i + 1 : i + n + 1] = jr + ro[1:]
        p_val[jp : jp + len(pv)] = pv
        r_val[jr : jr + len(rv)] = rv.astype(np.int16)
        i, jp, jr = i + n, jp + len(pv), jr + len(rv)
        print(f"  row group {g + 1}/{pf.num_row_groups}", flush=True)
    np.save(d / "ik14.npy", ik)
    for m in (p_off, r_off, p_val, r_val):
        m.flush()
    print("done")


if __name__ == "__main__":
    main()

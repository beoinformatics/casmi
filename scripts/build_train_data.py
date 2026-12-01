"""Training index for the contrastive ranker -> artifacts/train/index.npz + info.json.

For every usable train-split spectrum: library row, DB row of its structure (fingerprint index),
collision energy (mean eV, -1 if unknown) and instrument string id. Also: per DB row, the
[lo, hi) window of DB rows within +-ppm (hard-negative pool).

    python scripts/build_train_data.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import chem
from casmi.models import featurize as F
from casmi.pipeline import library_junk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--splits", default="artifacts/splits/row_assign.parquet")
    ap.add_argument("--out", default="artifacts/train")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--all-adducts", action="store_true", help="not only the 10 test adducts")
    ap.add_argument(
        "--include-val", action="store_true", help="final models (2026-11-30): validation too"
    )
    args = ap.parse_args()
    t0 = time.time()

    meta = pd.read_parquet(Path(args.library) / "meta.parquet")
    assign = pd.read_parquet(args.splits)
    extra = pq.read_table(
        args.train, columns=["inchikey14", "collision_energy_ev", "instrument_type"]
    ).to_pandas()
    in_split = np.ones(len(assign), bool) if args.include_val else assign.split.to_numpy() == 0
    use = in_split & ~assign.junk.to_numpy() & (meta.n.to_numpy() > 0)
    use &= ~library_junk(meta)
    if not args.all_adducts:
        use &= meta.adduct.isin(chem.TEST_ADDUCTS).to_numpy()
    else:
        # singly charged only: a z >= 2 precursor mixes 1+ and 2+ fragments that no peak-wise
        # rescaling can separate, and the library cut peaks above its (halved) precursor m/z
        def z1(a):
            try:
                return abs(chem.parse_adduct(a).charge) == 1
            except ValueError:
                return False

        ok = {a: z1(a) for a in meta.adduct.unique()}
        use &= meta.adduct.map(ok).to_numpy(bool)

    db_ik = pq.read_table(args.db, columns=["ik14"]).column(0).to_pandas()
    db_row = pd.Series(np.arange(len(db_ik)), index=db_ik.values)
    db_row = db_row[~db_row.index.duplicated()]
    struct_row = extra.inchikey14.map(db_row)
    use &= struct_row.notna().to_numpy()
    rows = np.flatnonzero(use)

    ce = np.array(
        [
            np.nanmean(v) if v is not None and len(v) and np.isfinite(v).any() else -1.0
            for v in extra.collision_energy_ev.to_numpy()[rows]
        ],
        np.float32,
    )
    inst = np.array(
        [
            F.INSTRUMENTS.index(F.instrument_family(s))
            for s in extra.instrument_type.to_numpy()[rows]
        ],
        np.int8,
    )

    mass = pq.read_table(args.db, columns=["mass"]).column(0).to_numpy()
    lo = np.searchsorted(mass, mass * (1 - args.ppm * 1e-6), side="left")
    hi = np.searchsorted(mass, mass * (1 + args.ppm * 1e-6), side="right")

    lib_of = meta.ingest_lib.to_numpy()[rows]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "index.npz",
        rows=rows,
        struct=struct_row.to_numpy()[rows].astype(np.int64),
        ce=ce,
        instrument=inst,
        is_e180=(lib_of == "enveda-180"),
        is_timstof=np.isin(lib_of, ["enveda-180", "enveda-np-examples"]),
        win_lo=lo.astype(np.int64),
        win_hi=hi.astype(np.int64),
    )
    n_struct = len(np.unique(struct_row.to_numpy()[rows]))
    win = hi - lo - 1
    info = {
        "spectra": int(len(rows)),
        "structures": n_struct,
        "ppm": args.ppm,
        "hard_neg_pool_median": float(np.median(win)),
        "all_adducts": args.all_adducts,
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

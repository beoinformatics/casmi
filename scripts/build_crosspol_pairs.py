"""Training data for the cross-polarity matcher (negative -> positive spectrum, 2026-11-28).

Rows from the preprocessed library (train + MassBank + GNPS). All validation structures
(artifacts/splits/structures.parquet, every split) are dropped. Roles:
  pair   structures with spectra in both modes: up to MAX_PER_MODE negative and positive rows each
  pool   positive rows of every other structure (up to MAX_POOL each): hard negatives = positive
         spectra of other structures in the anchor's mass window (the test-time library)
Holdout: HOLDOUT share of pair structures by ik14 hash (training check, never trained on).
Peaks: top N_PEAKS by intensity (library intensities: sqrt, max 1), m/z-sorted.

Out: artifacts/crosspol/{rows.parquet, peaks.npz}

    python scripts/build_crosspol_pairs.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.candidates.library import SpectralLibrary
from casmi.models import featurize as feat

MAX_PER_MODE, MAX_POOL, N_PEAKS, HOLDOUT = 6, 2, 64, 0.03
OUT = Path("artifacts/crosspol")


def main() -> None:
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    m = lib.meta[["ik14", "mass", "adduct", "ionization_mode", "precursor_mz", "n"]].copy()
    m["row"] = np.arange(len(m))
    tr = pq.read_table("data/raw/train.parquet", columns=["instrument_type", "collision_energy_ev"])
    inst = list(tr.column("instrument_type").to_pandas())
    ce = list(tr.column("collision_energy_ev").to_pandas())
    for p in ("artifacts/library_ext_massbank", "artifacts/library_ext_gnps"):
        e = pd.read_parquet(Path(p) / "meta.parquet", columns=["instrument", "ce_ev"])
        inst += list(e.instrument)
        ce += list(e.ce_ev)
    m["instrument"] = [feat.INSTRUMENTS.index(feat.instrument_family(x)) for x in inst]
    m["ce"] = pd.to_numeric(pd.Series(ce), errors="coerce").fillna(-1.0).to_numpy(np.float32)
    m["adduct_i"] = m.adduct.map(feat.ADDUCT_INDEX).fillna(feat.ADDUCT_INDEX["other"]).astype(int)
    m["mode_i"] = (m.ionization_mode == "negative").astype(int)
    miss = m.precursor_mz.isna()  # a few library rows: neutral mass +- proton
    m.loc[miss, "precursor_mz"] = m.mass[miss] + np.where(m.mode_i[miss] == 1, -1, 1) * 1.007276
    val = set(pd.read_parquet("artifacts/splits/structures.parquet").ik14)
    m = m[(m.n > 0) & ~m.ik14.isin(val) & m.ionization_mode.isin(feat.MODES)]
    print(f"{len(m):,} rows, {m.ik14.nunique():,} structures; {len(val):,} validation dropped")
    modes = m.groupby("ik14").mode_i.nunique()
    both = set(modes.index[modes == 2])
    m = m.sample(frac=1.0, random_state=0)
    p = m[m.ik14.isin(both)].groupby(["ik14", "mode_i"]).head(MAX_PER_MODE).assign(role="pair")
    q = m[~m.ik14.isin(both) & (m.mode_i == 0)].groupby("ik14").head(MAX_POOL).assign(role="pool")
    d = pd.concat([p, q]).sort_values(["mass", "row"]).reset_index(drop=True)
    h = d.ik14.map(lambda k: int(hashlib.sha1(k.encode()).hexdigest()[:8], 16) / 2**32)
    d["holdout"] = (d.role == "pair") & (h < HOLDOUT)
    mz_all, it_all, off = [], [], [0]
    for r in d.row.to_numpy():
        mz, it = lib.spectrum(int(r))
        if len(it) > N_PEAKS:
            k = np.sort(np.argsort(-it)[:N_PEAKS])
            mz, it = mz[k], it[k]
        mz_all.append(mz.astype(np.float32))
        it_all.append(it.astype(np.float16))
        off.append(off[-1] + len(mz))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "peaks.npz", mz=np.concatenate(mz_all), it=np.concatenate(it_all),
             off=np.asarray(off, np.int64))  # fmt: skip
    cols = ["ik14", "mass", "precursor_mz", "adduct_i", "mode_i", "instrument", "ce", "role",
            "holdout", "row"]  # fmt: skip
    d[cols].to_parquet(OUT / "rows.parquet")
    pr = d[d.role == "pair"]
    print(f"pair: {pr.ik14.nunique():,} structures ({pr[pr.holdout].ik14.nunique():,} holdout), "
          f"{(pr.mode_i == 1).sum():,} negative / {(pr.mode_i == 0).sum():,} positive rows; "
          f"pool: {(d.role == 'pool').sum():,} positive rows; peaks {off[-1]:,}")  # fmt: skip


if __name__ == "__main__":
    main()

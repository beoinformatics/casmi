"""Side tables for train_subform.py, so the GPU pod needs only ``artifacts/subform/``.

    python scripts/prep_subform.py --data artifacts/subform

Writes ``meta.npz``: per spectrum (in part order) precursor m/z, adduct / mode / instrument
indexes, CE, parent formula counts, index into a unique-structure fingerprint table
(Morgan2/2048, packed), a scaffold-family holdout flag; and, for holdout structures, up to
``--n-cand`` DB isomers from the structure's ±10 ppm window (packed fingerprints) for the
retrieval monitor.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.annotate import ELEMENTS
from casmi.formula import parse_formula
from casmi.models import featurize as feat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/subform")
    ap.add_argument("--holdout-frac", type=float, default=0.02)
    ap.add_argument("--n-cand", type=int, default=127)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    parts = sorted(glob.glob(f"{args.data}/part_*.npz"))
    rows = np.concatenate([np.load(p)["row"] for p in parts])
    struct = np.concatenate([np.load(p)["struct"] for p in parts])
    print(f"{len(rows):,} spectra in {len(parts)} parts")
    lib = pd.read_parquet(
        "artifacts/library/meta.parquet", columns=["precursor_mz", "adduct", "ionization_mode"]
    )
    rc = pd.read_parquet("artifacts/rows_cache.parquet", columns=["formula"])
    z = np.load("artifacts/train/index.npz")
    pos = pd.Series(np.arange(len(z["rows"])), index=z["rows"])
    k = pos.reindex(rows).to_numpy()
    m = lib.iloc[rows]
    parent = np.zeros((len(rows), len(ELEMENTS)), np.uint8)
    for i, f in enumerate(rc.formula.to_numpy()[rows]):
        try:
            c = parse_formula(f)
        except (ValueError, TypeError):
            continue
        parent[i] = [min(c.get(e, 0), 255) for e in ELEMENTS]

    u, sidx = np.unique(struct, return_inverse=True)
    fp_all = np.load("artifacts/db/fp_morgan2_2048.npy", mmap_mode="r")
    fp_u = np.asarray(fp_all[u])
    sm = pd.read_parquet("artifacts/train/struct_meta_pool.parquet").set_index("db_row").reindex(u)
    fam = sm.scaffold.fillna("").to_numpy().astype(str)
    fam[fam == ""] = [f"_{r}" for r in u[fam == ""]]
    rng = np.random.default_rng(args.seed)
    fams = np.unique(fam)
    held = set(fams[rng.random(len(fams)) < args.holdout_frac])
    hold_u = np.array([f in held for f in fam])

    # retrieval monitor: DB isomers in each holdout structure's window
    hu = np.flatnonzero(hold_u)
    cand = np.full((len(hu), args.n_cand), -1, np.int64)
    for j, ui in enumerate(hu):
        s = u[ui]
        lo, hi = int(z["win_lo"][s]), int(z["win_hi"][s])
        c = np.setdiff1d(np.arange(lo, hi), [s])
        if len(c) > args.n_cand:
            c = rng.choice(c, args.n_cand, replace=False)
        cand[j, : len(c)] = c
    flat = np.unique(cand[cand >= 0])
    cand_fp = np.asarray(fp_all[flat])
    cand_idx = np.where(cand >= 0, np.searchsorted(flat, np.maximum(cand, 0)), -1)

    out = Path(args.data) / "meta.npz"
    np.savez(
        out,
        precursor_mz=m.precursor_mz.to_numpy(np.float32),
        adduct=m.adduct.map(feat.ADDUCT_INDEX)
        .fillna(feat.ADDUCT_INDEX["other"])
        .to_numpy(np.int64),
        mode=(m.ionization_mode.to_numpy() == "negative").astype(np.int64),
        instrument=z["instrument"][k].astype(np.int64),
        ce=z["ce"][k].astype(np.float32),
        parent=parent,
        sidx=sidx.astype(np.int64),
        fp_u=fp_u,
        hold_u=hold_u,
        hold_struct_u=hu,  # positions into fp_u of holdout structures, aligned with cand_idx
        cand_idx=cand_idx,
        cand_fp=cand_fp,
    )
    nh = hold_u[sidx].sum()
    print(
        f"{len(u):,} structures, holdout {hold_u.sum():,} ({nh:,} spectra);"
        f" median candidates {np.median((cand >= 0).sum(1)):.0f} -> {out}"
    )


if __name__ == "__main__":
    main()

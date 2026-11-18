"""How much of a training spectrum can the substructure model be supervised on?

    python scripts/annot_coverage.py --n 3000

Per family-honest training spectrum (as in build_proton_labels.py), intensity share of peaks
below the precursor that are (a) explained by a sub-formula of the true formula, (b) explained
by a depth-1 bridge fragment of the true structure (+-2 H, the proton-label definition), and the
same two numbers for a decoy spectrum shifted by -0.4 Da (chance level). Also the ambiguity
(sub-formulas within tolerance per explained peak).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from casmi import annotate
from casmi.candidates.library import SpectralLibrary
from casmi.formula import M_H, M_PROTON
from casmi.models.ffm import fragment_pairs

PPM, MIN_DA = 15.0, 0.003


def depth1_explained(mz: np.ndarray, pairs, sign: float) -> np.ndarray:
    ok = np.zeros(len(mz), bool)
    if not pairs:
        return ok
    masses = np.array([m for p in pairs for m in (p[3], p[4])])
    for h in range(-2, 3):
        t = np.sort(masses + sign * M_PROTON + h * M_H)
        tol = np.maximum(mz * PPM * 1e-6, MIN_DA)
        j = np.searchsorted(t, mz - tol)
        k = np.searchsorted(t, mz + tol, side="right")
        ok |= k > j
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    lib = SpectralLibrary("artifacts/library")
    z = np.load("artifacts/train/index.npz")
    rows, struct = z["rows"], z["struct"]
    sm = pd.read_parquet("artifacts/train/struct_meta_pool.parquet").set_index("db_row")
    near = sm.max_tan_val.reindex(struct).to_numpy(float) >= 0.7
    rows = rows[~np.nan_to_num(near, nan=False).astype(bool)]
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(rows, args.n, replace=False))
    rc = pd.read_parquet(
        "artifacts/rows_cache.parquet",
        columns=["normalized_smiles", "adduct", "precursor_mz", "ionization_mode", "formula"],
    )
    rc = rc.iloc[rows]
    out = []
    for r, smi, add, pmz, mode, f in zip(
        rows, *[rc[c].to_numpy() for c in rc.columns], strict=True
    ):
        mz, it = lib.spectrum(r)
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        keep = mz < pmz - 0.5
        mz, it = mz[keep], it[keep]
        if len(mz) == 0 or it.sum() <= 0 or not isinstance(f, str):
            continue
        sign = 1.0 if mode == "positive" else -1.0
        pairs = fragment_pairs(smi)
        rec = {"mode": mode, "n_peaks": len(mz)}
        for tag, shift in (("", 0.0), ("decoy_", -0.4)):
            a = annotate.annotate(f, mz + shift, pmz, add)
            d1 = depth1_explained(mz + shift, pairs, sign)
            w = it / it.sum()
            rec[tag + "sub"] = float(w[a.ok].sum())
            rec[tag + "d1"] = float(w[d1].sum())
            rec[tag + "d1_of_sub"] = float(w[a.ok & d1].sum())
            if not tag:
                rec["n_alt_med"] = float(np.median(a.n_alt[a.ok])) if a.ok.any() else np.nan
                rec["uniq"] = float(w[a.ok & (a.n_alt == 1)].sum())
        out.append(rec)
    df = pd.DataFrame(out)
    print(f"{len(df)} spectra in {time.time() - t0:.0f}s")
    cols = ["sub", "decoy_sub", "d1", "decoy_d1", "d1_of_sub", "uniq", "n_alt_med", "n_peaks"]
    print(df.groupby("mode")[cols].median().round(3).to_string())
    print(df[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()

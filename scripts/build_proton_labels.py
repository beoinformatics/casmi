"""Track 4, step 1: "who gets the proton" labels from the training spectra (meta/ideas_plan.md).

    python scripts/build_proton_labels.py --max-spectra 400000 --out artifacts/proton/labels.parquet

For every sampled training spectrum (structure known, family-honest: structures within 0.70 of a
validation or fusion-pool answer excluded via struct_meta_pool), every bridge bond (depth-1
cleavage) gives two complementary fragments. Each side can appear as an ion only if it keeps the
charge: m/z = fragment mass + M_PROTON (positive) / - M_PROTON (negative), with -2..+2 hydrogen
rearrangements as in casmi.models.cleavage. The spectrum says which side appears and how strongly.
Rows: one per (spectrum, bridge bond) where at least one side is observed; columns include both
fragment SMILES, masses, intensities and the collision energy, so a pairwise model
P(side A keeps the charge | fragments, mode, energy) can be trained on them.
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from casmi import chem
from casmi.candidates.library import SpectralLibrary
from casmi.formula import M_H, M_PROTON
from casmi.models.cleavage import bond_table

PPM, MIN_DA, MIN_REL = 15.0, 0.003, 0.01
_LIB: SpectralLibrary | None = None
_BT: dict = {}


def fragment_pairs(smiles: str):
    """Per bridge bond: (u, v, atoms_a, mass_a, mass_b, frag_a, frag_b, bond_order)."""
    mol = Chem.MolFromSmiles(smiles)
    bt = bond_table(smiles)
    if mol is None or bt is None:
        return []
    atom_mass = np.array(
        [chem.element_mass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()]
    )
    total = atom_mass.sum()
    out = []
    for k, side in enumerate(bt.sides):
        if side is None:
            continue
        u, v = int(bt.bonds[k][0]), int(bt.bonds[k][1])
        a = [int(x) for x in side]
        b = sorted(set(range(mol.GetNumAtoms())) - set(a))
        if not a or not b:
            continue
        try:
            fa = Chem.MolFragmentToSmiles(mol, atomsToUse=a, canonical=True)
            fb = Chem.MolFragmentToSmiles(mol, atomsToUse=b, canonical=True)
        except Exception:
            continue
        ma = float(atom_mass[a].sum())
        order = mol.GetBondBetweenAtoms(u, v).GetBondTypeAsDouble()
        out.append((u, v, len(a), ma, float(total - ma), fa, fb, order))
    return out


def side_intensity(mz: np.ndarray, it: np.ndarray, mass: float, sign: float) -> float:
    """Relative intensity of the strongest peak explaining ``mass`` as a charged fragment."""
    best = 0.0
    for h in range(-2, 3):
        target = mass + sign * M_PROTON + h * M_H
        tol = max(target * PPM * 1e-6, MIN_DA)
        j = np.searchsorted(mz, target - tol)
        k = np.searchsorted(mz, target + tol, side="right")
        if k > j:
            best = max(best, float(it[j:k].max()))
    return best


def label_rows(args) -> list[tuple]:
    rows, smiles_of, mode_of, ce_of, adduct_of, ik_of, keep_all = args
    out = []
    for r in rows:
        smi = smiles_of[r]
        if smi not in _BT:
            _BT[smi] = fragment_pairs(smi)
        pairs = _BT[smi]
        if not pairs:
            continue
        mz, it = _LIB.spectrum(r)
        if len(it) == 0 or it.max() <= 0:
            continue
        mz = np.asarray(mz, float)
        rel = np.asarray(it, float) / float(it.max())
        sign = 1.0 if mode_of[r] == "positive" else -1.0
        pmz_cut = mz.max() if len(mz) else 0.0
        for u, v, n_a, ma, mb, fa, fb, order in pairs:
            ia = side_intensity(mz, rel, ma, sign)
            ib = side_intensity(mz, rel, mb, sign)
            if max(ia, ib) < MIN_REL and not keep_all:
                continue
            out.append(
                (
                    int(r),
                    ik_of[r],
                    smi,
                    mode_of[r],
                    adduct_of[r],
                    float(ce_of[r]),
                    u,
                    v,
                    n_a,
                    ma,
                    mb,
                    fa,
                    fb,
                    order,
                    ia,
                    ib,
                    pmz_cut,
                )
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--index", default="artifacts/train/index.npz")
    ap.add_argument("--struct-meta", default="artifacts/train/struct_meta_pool.parquet")
    ap.add_argument("--exclude-val-sim", type=float, default=0.7)
    ap.add_argument("--rows-cache", default="artifacts/rows_cache.parquet")
    ap.add_argument("--ce-cache", default="artifacts/ce_inst_cache.parquet")
    ap.add_argument("--max-spectra", type=int, default=400_000)
    ap.add_argument("--per-struct", type=int, default=2)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/proton/labels.parquet")
    ap.add_argument(
        "--all",
        action="store_true",
        help="keep every bridge cleavage, observed or not (negatives for a cleavage-probability"
        " model); default keeps only cleavages with an observed side",
    )
    args = ap.parse_args()
    t0 = time.time()
    global _LIB
    _LIB = SpectralLibrary(args.library)
    z = np.load(args.index)
    rows, struct = z["rows"], z["struct"]
    sm = pd.read_parquet(args.struct_meta).set_index("db_row")
    near = sm.max_tan_val.reindex(struct).to_numpy(float) >= args.exclude_val_sim
    keep = ~np.nan_to_num(near, nan=False).astype(bool)
    rows, struct = rows[keep], struct[keep]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(rows))
    rows, struct = rows[perm], struct[perm]
    pick = pd.Series(np.arange(len(rows))).groupby(struct).head(args.per_struct).to_numpy()
    pick = pick[: args.max_spectra]
    rows = np.sort(rows[pick])
    print(
        f"{len(rows):,} spectra of {len(np.unique(struct[pick])):,} structures"
        f" ({keep.sum():,} family-honest index rows)",
        flush=True,
    )

    rc = pd.read_parquet(
        args.rows_cache, columns=["ik14", "normalized_smiles", "ionization_mode", "adduct"]
    )
    ce = pd.read_parquet(args.ce_cache).ce.to_numpy(np.float32)
    smiles_of, mode_of = rc.normalized_smiles.to_numpy(), rc.ionization_mode.to_numpy()
    adduct_of, ik_of = rc.adduct.to_numpy(), rc.ik14.to_numpy()
    chunks = [rows[i :: args.workers * 8] for i in range(args.workers * 8)]
    jobs = [(c, smiles_of, mode_of, ce, adduct_of, ik_of, args.all) for c in chunks if len(c)]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            parts = pool.map(label_rows, jobs)
    else:
        parts = [label_rows(j) for j in jobs]
    cols = [
        "row",
        "ik14",
        "smiles",
        "mode",
        "adduct",
        "ce",
        "bond_u",
        "bond_v",
        "n_atoms_a",
        "mass_a",
        "mass_b",
        "frag_a",
        "frag_b",
        "bond_order",
        "i_a",
        "i_b",
        "max_mz",
    ]
    df = pd.DataFrame([x for p in parts for x in p], columns=cols)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    one = (df.i_a >= MIN_REL) ^ (df.i_b >= MIN_REL)
    both = (df.i_a >= MIN_REL) & (df.i_b >= MIN_REL)
    heavier_a = df.mass_a > df.mass_b
    a_wins = df.i_a > df.i_b
    n_a = df.frag_a.str.count("N") > 0
    n_b = df.frag_b.str.count("N") > 0
    nrule = n_a ^ n_b
    print(
        f"{len(df):,} labelled cleavages from {df.row.nunique():,} spectra in"
        f" {time.time() - t0:.0f}s;"
        f" one side observed {one.mean():.2f}, both {both.mean():.2f}; baselines: heavier side wins"
        f" {np.mean(heavier_a == a_wins):.2f}; where exactly one side has N, that side wins"
        f" {np.mean((n_a == a_wins)[nrule]):.2f} (n={int(nrule.sum()):,}) -> {args.out}"
    )


if __name__ == "__main__":
    main()

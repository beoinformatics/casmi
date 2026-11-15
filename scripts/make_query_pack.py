"""Pack validation queries with their spectra and isomer candidates into one small parquet.

    python scripts/make_query_pack.py --splits np_tune nplib_holdout e180_holdout --max-heavy 15 \
        --out artifacts/packs/small15.parquet

The forward-model ranking check (scripts/cleavage_rank_check.py --pack ...) then needs neither the
1 GB library nor the DB, so an experiment pod uploads megabytes. One row per query: qid, split,
smiles, formula, adducts / precursor_mz / mz / intensity lists (<= --max-spectra easy-adduct
spectra), and the candidate isomer SMILES from the ±ppm DB window (true structure included).
Competition-derived: keep it under artifacts/ (gitignored), never on a persistent volume.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.candidates.baseline import query_mass  # noqa: E402
from casmi.candidates.db import CandidateDB  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402

EASY_ADDUCTS = ("[M+H]+", "[M-H]-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["np_tune", "nplib_holdout", "e180_holdout"])
    ap.add_argument("--max-heavy", type=int, default=15)
    ap.add_argument("--adducts", nargs="*", default=list(EASY_ADDUCTS))
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--max-isomers", type=int, default=200)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--ce", default="artifacts/fragments_small/row_ce.npy", help="per-row CE .npy")
    ap.add_argument("--out", default="artifacts/packs/small15.parquet")
    args = ap.parse_args()
    row_ce = np.load(args.ce) if Path(args.ce).exists() else None

    t0 = time.time()
    lib = SpectralLibrary(args.library)
    st_lib = pd.read_parquet(Path(args.library) / "structures.parquet").drop_duplicates("ik14")
    rows = lib.meta.assign(
        normalized_smiles=lib.meta.ik14.map(dict(zip(st_lib.ik14, st_lib.smiles, strict=True)))
    )
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    db = CandidateDB(args.db, meta=None)
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    recs = []
    for q in queries:
        m = Chem.MolFromSmiles(q.smiles)
        easy = [i for i, a in enumerate(q.adducts) if a in args.adducts]
        if m is None or m.GetNumAtoms() > args.max_heavy or not easy:
            continue
        sel = easy[: args.max_spectra]
        key = chem.inchikey14(q.smiles)
        true_f = chem.formula(q.smiles)
        win = db.query(query_mass(q.precursor_mz, q.adducts), ppm=args.ppm)
        iso = win[win.formula == true_f].smiles.tolist()
        is_true = [chem.inchikey14(s) == key for s in iso]
        true_smi = next((s for s, t in zip(iso, is_true, strict=True) if t), None)
        dec = [s for s, t in zip(iso, is_true, strict=True) if not t]
        if len(dec) > args.max_isomers:
            dec = [dec[i] for i in rng.choice(len(dec), args.max_isomers, replace=False)]
        spectra = [lib.spectrum(r) for r in q.rows[sel]]
        recs.append(
            {
                "qid": q.qid,
                "split": q.split,
                "smiles": q.smiles,
                "formula": true_f,
                "n_heavy": m.GetNumAtoms(),
                "adducts": [q.adducts[i] for i in sel],
                "precursor_mz": q.precursor_mz[sel].tolist(),
                "ce": [float(row_ce[r]) if row_ce is not None else -1.0 for r in q.rows[sel]],
                "mz": [s[0].astype(np.float64).tolist() for s in spectra],
                "intensity": [s[1].astype(np.float64).tolist() for s in spectra],
                "in_window": true_smi is not None,
                "true_smiles_db": true_smi,
                "n_isomers": len(iso),
                "decoys": dec,
            }
        )
    df = pd.DataFrame(recs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    size = Path(args.out).stat().st_size / 1e6
    print(df.groupby("split").size().to_dict())
    print(f"{len(df)} queries -> {args.out} ({size:.1f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

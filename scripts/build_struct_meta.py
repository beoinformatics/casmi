"""Per training structure (DB row in artifacts/train/index.npz): max Tanimoto to any validation
answer, Murcko scaffold and scaffold-family size -> artifacts/train/struct_meta.parquet.

    python scripts/build_struct_meta.py            # ~3 min on the laptop

Read by casmi.models.data.ContrastiveSampler (SamplerConfig.struct_meta) for the family-level
holdout (`exclude_val_sim`: the protein-style rule that no training structure may be within a
similarity threshold of a validation answer), scaffold-family weighting of the positives
(`family_power`) and a scaffold-level monitoring holdout (`holdout_by_family`). Motivation:
EXPERIMENTS 2026-11-17 — 74 % of validation answers have a training structure at Tanimoto
>= 0.70 and the ranker's MRR falls from 0.58-0.76 on those to 0.28-0.35 on novel answers.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.Chem.Scaffolds import MurckoScaffold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/train/index.npz")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--out", default="artifacts/train/struct_meta.parquet")
    ap.add_argument(
        "--extra-holdout",
        nargs="*",
        default=[],
        help="files with one metric IK14 per line treated like validation answers (e.g. the"
        " fusion pool, artifacts/splits/pool_ik14.txt), so their families can be excluded too",
    )
    args = ap.parse_args()
    t0 = time.time()

    struct = np.unique(np.load(args.index)["struct"])
    smiles = pq.read_table(args.db, columns=["smiles"]).column(0).to_numpy()[struct]
    gen = G.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(s):
        m = Chem.MolFromSmiles(s)
        return gen.GetFingerprint(m) if m is not None else None

    def scaffold(s):
        try:
            m = Chem.MolFromSmiles(s)
            return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) if m else ""
        except Exception:
            return ""

    tfp = [fp(s) for s in smiles]
    ok = np.array([f is not None for f in tfp])
    print(f"{len(struct):,} training structures ({ok.sum():,} parsable), {time.time() - t0:.0f}s")

    val = pd.read_parquet(Path(args.split_dir) / "structures.parquet")
    lib = pd.read_parquet(Path(args.library) / "structures.parquet").drop_duplicates("ik14")
    hold = set(val.ik14)
    for f in args.extra_holdout:
        hold |= set(Path(f).read_text().split())
    vsmi = lib[lib.ik14.isin(hold)].smiles
    best = np.zeros(len(struct))
    tfp_ok = [f for f in tfp if f is not None]
    for s in vsmi:
        f = fp(s)
        if f is not None:
            best[ok] = np.maximum(best[ok], DataStructs.BulkTanimotoSimilarity(f, tfp_ok))
    print(f"max Tanimoto to {len(vsmi)} validation answers done ({time.time() - t0:.0f}s)")

    scaf = [scaffold(s) for s in smiles]
    # acyclic structures share the empty scaffold; treat each as its own family
    scaf = [sc if sc else f"acyclic:{r}" for sc, r in zip(scaf, struct, strict=True)]
    fam = pd.Series(scaf).map(pd.Series(scaf).value_counts()).to_numpy()
    out = pd.DataFrame({"db_row": struct, "max_tan_val": best, "scaffold": scaf, "fam_size": fam})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    for thr in (0.55, 0.7, 0.85):
        print(f"  structures within {thr} of a validation answer: {(best >= thr).sum():,}")
    print(
        f"  {len(set(scaf)):,} scaffold families; structures in families >= 10: "
        f"{(fam >= 10).mean():.2f} -> {args.out} ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()

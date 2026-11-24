"""Structure-only priors for window candidates (user, 2026-11-24: synthesizability + natural-
product likeness instead of a documentation prior). RDKit Contrib NP-likeness (Ertl 2008) and SA
score (Ertl & Schuffenhauer 2009) per unique IK14 of the given window parquets.

    python scripts/structure_prior_scores.py artifacts/cmp/peakatom_D_np_tune.parquet \
        artifacts/cmp/peakatom_D.parquet --out artifacts/cmp/structure_prior.parquet
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer  # noqa: E402
import sascorer  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_NP = None


def score(smi: str) -> tuple[float, float]:
    global _NP
    if _NP is None:
        _NP = npscorer.readNPModel()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return float("nan"), float("nan")
    try:
        return float(npscorer.scoreMol(m, _NP)), float(sascorer.calculateScore(m))
    except Exception:
        return float("nan"), float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows", nargs="+")
    ap.add_argument("--out", default="artifacts/cmp/structure_prior.parquet")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    ik = sorted(set().union(*(set(pd.read_parquet(w, columns=["ik14"]).ik14) for w in a.windows)))
    smi = (
        pq.read_table(a.db, columns=["ik14", "smiles"], filters=[("ik14", "in", ik)])
        .to_pandas()
        .drop_duplicates("ik14")
    )
    print(f"{len(smi):,} unique candidates", flush=True)
    with Pool(a.workers) as p:
        r = p.map(score, smi.smiles.tolist(), chunksize=500)
    smi["np_like"], smi["sa"] = zip(*r, strict=True)
    smi[["ik14", "np_like", "sa"]].to_parquet(a.out, index=False)
    print(smi[["np_like", "sa"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()

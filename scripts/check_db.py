"""Phase 2 exit check: recall of the true structure within the mass window, candidate counts,
lookup time.

    python scripts/check_db.py --ppm 5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import chem, splits
from casmi.candidates.db import CandidateDB


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--ppm", type=float, nargs="*", default=[3.0, 5.0, 10.0])
    args = ap.parse_args()

    t0 = time.time()
    db = CandidateDB(args.db, columns=["ik14", "in_pubchem", "in_coconut", "in_train"])
    print(f"DB: {len(db):,} structures, loaded in {time.time() - t0:.1f}s")

    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    cols = ["inchikey14", "adduct", "precursor_mz"]
    rows = pq.read_table(args.train, columns=cols).to_pandas()
    q = rows[assign.is_query.to_numpy()].copy()
    code = {v: k for k, v in splits.SPLIT_CODES.items()}
    q["split"] = assign.split[assign.is_query].map(code).to_numpy()
    q["m"] = [chem.neutral_mass(mz, a) for mz, a in zip(q.precursor_mz, q.adduct, strict=True)]
    g = q.groupby("inchikey14").agg(split=("split", "first"), m=("m", "median")).reset_index()

    for ppm in args.ppm:
        hits, counts, src, times = [], [], [], []
        for ik, m in zip(g.inchikey14, g.m, strict=True):
            t = time.perf_counter()
            win = db.query(m, ppm=ppm)
            times.append(time.perf_counter() - t)
            counts.append(len(win))
            hit = win[win.ik14 == ik]
            hits.append(len(hit) > 0)
            src.append(
                "none"
                if hit.empty
                else (
                    "pubchem"
                    if hit.in_pubchem.iat[0]
                    else "coconut"
                    if hit.in_coconut.iat[0]
                    else "train-only"
                )
            )
        g["hit"] = hits
        g["n"] = counts
        g["src"] = src
        print(f"\n=== ±{ppm:g} ppm ===")
        print(
            g.groupby("split")
            .agg(
                n=("hit", "size"),
                recall=("hit", "mean"),
                cand_median=("n", "median"),
                cand_p95=("n", lambda s: s.quantile(0.95)),
            )
            .to_string(float_format=lambda x: f"{x:.4f}")
        )
        print("hit source:", g.src.value_counts().to_dict())
        t = np.array(times) * 1e3
        print(f"lookup: median {np.median(t):.1f} ms, p95 {np.percentile(t, 95):.1f} ms")
        miss = g[~g.hit]
        if len(miss):
            print(f"misses ({len(miss)}), first 5:", miss.head().to_dict(orient="records"))


if __name__ == "__main__":
    main()

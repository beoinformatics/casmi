"""End-to-end inference: test.parquet -> submission.csv.

    python -m casmi.pipeline --test data/raw/test.parquet --artifacts artifacts --out submission.csv

Artifacts layout (what scripts/package_kaggle.py bundles):
    <artifacts>/library/{peaks.npz, meta.parquet, structures.parquet, config.json}
    <artifacts>/db/candidates.parquet

The library is every train spectrum except bad labels (physical |ppm| > 100 for its labelled
structure). Spectra are preprocessed with the config stored in library/config.json, so test and
library preprocessing always match.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import chem, io
from casmi.candidates.baseline import BaselineConfig, BaselineRanker
from casmi.candidates.db import CandidateDB
from casmi.candidates.library import SpectralLibrary

FALLBACK_PPM = (10.0, 30.0, 100.0)


def library_junk(meta: pd.DataFrame, junk_ppm: float = 100.0) -> np.ndarray:
    """Physical ppm of each library spectrum against its labelled structure. Unparsable
    adducts are kept."""
    junk = np.zeros(len(meta), bool)
    for add, idx in meta.groupby("adduct").indices.items():
        try:
            a = chem.parse_adduct(add)
        except ValueError:
            continue
        theo = a.n_mol * meta.mass.to_numpy()[idx] + a.delta - a.charge * chem.ELECTRON_MASS
        theo /= abs(a.charge)
        ppm = (meta.precursor_mz.to_numpy()[idx] - theo) / theo * 1e6
        junk[idx] = np.abs(ppm) > junk_ppm
    return junk


def run(
    test_path: str,
    artifacts: str,
    out_path: str,
    cfg: BaselineConfig | None = None,
    limit: int | None = None,
    db_path: str | None = None,
) -> pd.DataFrame:
    cfg = cfg or BaselineConfig()
    t0 = time.time()
    art = Path(artifacts)
    lib = SpectralLibrary(str(art / "library"))
    lib.set_mask(~library_junk(lib.meta))
    pcfg = io.PreprocessConfig(
        **json.loads((art / "library/config.json").read_text())["preprocess"]
    )
    db = CandidateDB(db_path or str(art / "db/candidates.parquet"))
    print(f"candidate DB: {len(db):,} structures ({db_path or 'artifacts/db'})", flush=True)
    st = pd.read_parquet(art / "library/structures.parquet")
    ranker = BaselineRanker(lib, db, st, cfg)
    print(f"loaded artifacts in {time.time() - t0:.0f}s", flush=True)

    test = io.load_test(test_path)
    groups = list(test.groupby("molecule_id", sort=False))
    if limit:
        groups = groups[:limit]
    rows, t1 = [], time.time()
    for mid, g in groups:
        spectra = io.preprocess_frame(g, pcfg)
        modes = g.ionization_mode.to_numpy()
        out = []
        for ppm in FALLBACK_PPM:  # widen the window only if nothing was found
            ranker.cfg = BaselineConfig(**{**cfg.to_dict(), "ppm": ppm})
            out, _ = ranker.rank(g.precursor_mz.to_numpy(), g.adduct.tolist(), spectra, modes)
            if out:
                break
        rows.append((mid, ";".join(out) if out else "C"))
    ranker.cfg = cfg
    sub = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    sub.to_csv(out_path, index=False)
    dt = time.time() - t1
    print(
        f"{len(sub)} molecules in {dt:.0f}s ({dt / max(len(sub), 1):.2f} s/molecule); "
        f"total {time.time() - t0:.0f}s -> {out_path}",
        flush=True,
    )
    return sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/raw/test.parquet")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--db", default=None, help="candidate DB parquet (default: <artifacts>/db)")
    ap.add_argument("--cfg", default="", help="BaselineConfig overrides as JSON")
    args = ap.parse_args()
    cfg = BaselineConfig(**json.loads(args.cfg)) if args.cfg else None
    run(args.test, args.artifacts, args.out, cfg=cfg, limit=args.limit, db_path=args.db)


if __name__ == "__main__":
    main()

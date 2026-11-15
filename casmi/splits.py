"""Validation splits, by metric InChIKey14 (never by spectrum).

Structure-level splits (approved 2026-11-14):
* ``np_tune`` / ``np_holdout``: the `enveda-np-examples` structures, split 50/50. Tune on
  np_tune; report np_holdout. Never tune on np_holdout.
* ``e180_holdout``: 1,000 random `enveda-180` structures (instrument match). There's no NP
  filter, because enveda-180 is drug-like/synthetic: median NP-score -1.5, and only 0.1% pass.
* ``nplib_holdout``: 1,000 NP-like structures from the non-timsTOF libraries (chemistry match).
  NP-like means an RDKit NP-score >= the 25th percentile of the np-examples structures. Queries
  come from these libraries' own spectra.
* ``train``: everything else.

Every spectrum of a validation structure, from any library, is excluded from training.

Queries mimic test molecules: per validation structure, up to ``max_query_spectra`` spectra
from its query library (np-examples or enveda-180), restricted to the test adducts. The
structure's remaining spectra (other libraries, and non-query spectra of the same library)
form its reference spectra, which stay in the library only under sim-class-1.

Simulated classes (applied in scripts/evaluate.py):
* c1: library = train rows + reference rows of validation structures; candidate DB has all.
* c2: library = train rows only; candidate DB still contains the validation structures.
* c3: like c2, but validation structures are also removed from the candidate DB.

Rows flagged ``junk`` (precursor doesn't fit the structure) are excluded from library and
training, but never from queries (all query rows come from curated timsTOF libraries).
"""

from __future__ import annotations

import gzip
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import RDConfig

from casmi import chem

SPLIT_CODES = {"train": 0, "np_tune": 1, "np_holdout": 2, "e180_holdout": 3, "nplib_holdout": 4}
VAL_SPLITS = ("np_tune", "np_holdout", "e180_holdout", "nplib_holdout")
NPLIB_LIBS = ("mona", "riken", "msdial", "spectraverse", "gnps", "massbank")
QUERY_LIBS = {
    "np_tune": ("enveda-np-examples",),
    "np_holdout": ("enveda-np-examples",),
    "e180_holdout": ("enveda-180",),
    "nplib_holdout": NPLIB_LIBS,
}
ROW_COLS = [
    "ingest_lib",
    "normalized_smiles",
    "adduct",
    "precursor_mz",
    "precursor_error_ppm",
    "ionization_mode",
]


@dataclass(frozen=True)
class SplitConfig:
    seed: int = 0
    n_e180: int = 1000
    n_nplib: int = 1000
    np_score_quantile: float = 0.25
    nplib_candidate_pool: int = 6_000  # structures NP-scored before the threshold is applied
    mass_min: float = 140.0
    mass_max: float = 1200.0
    max_query_spectra: int = 9
    junk_ppm: float = 100.0


def _np_scorer():
    import sys

    sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer  # type: ignore

    with gzip.open(os.path.join(RDConfig.RDContribDir, "NP_Score", "publicnp.model.gz")) as f:
        model = pickle.load(f)
    return lambda smi: npscorer.scoreMol(Chem.MolFromSmiles(smi), model)


def load_rows(train_path: str, ik14_path: str, cache: str | None = None) -> pd.DataFrame:
    """Scalar train columns plus metric ik14 and mass, one row per spectrum (file order).

    The joined table is cached next to ik14_path (rows_cache.parquet) and rebuilt whenever
    either input is newer than the cache.
    """
    cache_p = Path(cache) if cache else Path(ik14_path).with_name("rows_cache.parquet")
    if cache_p.exists() and not Path(train_path).exists():  # e.g. on a pod without train.parquet
        return pd.read_parquet(cache_p)
    newest = max(Path(train_path).stat().st_mtime, Path(ik14_path).stat().st_mtime)
    if cache_p.exists() and cache_p.stat().st_mtime > newest:
        return pd.read_parquet(cache_p)
    rows = pq.read_table(train_path, columns=ROW_COLS).to_pandas()
    ik = pd.read_parquet(ik14_path)
    rows = rows.merge(ik, on="normalized_smiles", how="left", validate="many_to_one")
    assert rows.ik14.notna().all()
    rows.to_parquet(cache_p, index=False)
    return rows


def junk_mask(rows: pd.DataFrame, junk_ppm: float) -> np.ndarray:
    """Stored |ppm| > junk_ppm, except formate, where the stored ppm is wrong. For formate
    rows we recompute the physical ppm instead."""
    ppm = rows.precursor_error_ppm.to_numpy(dtype=float).copy()
    f = (rows.adduct == "[M+CH2O2-H]-").to_numpy()
    if f.any():
        theo = rows.loc[f, "mass"].to_numpy() + chem.parse_adduct("[M+CH2O2-H]-").offset
        ppm[f] = (rows.loc[f, "precursor_mz"].to_numpy() - theo) / theo * 1e6
    return np.abs(np.nan_to_num(ppm, nan=0.0)) > junk_ppm


def make_splits(rows: pd.DataFrame, cfg: SplitConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (structures, row_assign, info).

    structures: ik14, split, np_score (validation structures only, plus np threshold info)
    row_assign: per train row (file order): split (int8), is_query (bool), junk (bool)
    """
    rng = np.random.default_rng(cfg.seed)
    score = _np_scorer()
    test_adduct = rows.adduct.isin(chem.TEST_ADDUCTS).to_numpy()

    # np-examples structures -> tune / holdout
    np_ik = np.array(sorted(rows.loc[rows.ingest_lib == "enveda-np-examples", "ik14"].unique()))
    perm = rng.permutation(len(np_ik))
    half = len(np_ik) // 2
    struct = pd.DataFrame({"ik14": np_ik, "split": "np_holdout"})
    struct.loc[perm[:half], "split"] = "np_tune"
    smi_of = rows.drop_duplicates("ik14").set_index("ik14").normalized_smiles
    struct["np_score"] = [score(smi_of[k]) for k in struct.ik14]
    thr = float(np.quantile(struct.np_score, cfg.np_score_quantile))

    # enveda-180 random holdout (instrument match)
    taken = set(np_ik)
    in_range = (rows.mass >= cfg.mass_min) & (rows.mass <= cfg.mass_max)
    e = rows[(rows.ingest_lib == "enveda-180") & test_adduct & in_range & ~rows.ik14.isin(taken)]
    pool = np.array(sorted(e.ik14.unique()))
    e180_ik = rng.choice(pool, size=min(cfg.n_e180, len(pool)), replace=False)
    e180 = pd.DataFrame({"ik14": e180_ik, "split": "e180_holdout"})
    e180["np_score"] = [score(smi_of[k]) for k in e180.ik14]
    taken |= set(e180_ik)

    # NP-like holdout from non-timsTOF libraries (chemistry match). Exclude any structure that
    # has timsTOF spectra, so the two holdouts measure different things.
    timstof_ik = set(rows.ik14[rows.ingest_lib.isin(["enveda-180", "enveda-np-examples"])])
    n = rows[rows.ingest_lib.isin(NPLIB_LIBS) & test_adduct & in_range]
    n = n[~n.ik14.isin(taken | timstof_ik)]
    pool = np.array(sorted(n.ik14.unique()))
    pool = rng.choice(pool, size=min(cfg.nplib_candidate_pool, len(pool)), replace=False)
    pool_scores = np.array([score(smi_of[k]) for k in pool])
    ok = pool_scores >= thr
    pick = rng.choice(int(ok.sum()), size=min(cfg.n_nplib, int(ok.sum())), replace=False)
    nplib = pd.DataFrame(
        {"ik14": pool[ok][pick], "split": "nplib_holdout", "np_score": pool_scores[ok][pick]}
    )
    struct = pd.concat([struct, e180, nplib], ignore_index=True)

    # row assignment
    split_of = dict(zip(struct.ik14, struct.split.map(SPLIT_CODES), strict=True))
    split = rows.ik14.map(split_of).fillna(0).astype(np.int8).to_numpy()
    is_query = np.zeros(len(rows), dtype=bool)
    for name in VAL_SPLITS:
        cand = np.flatnonzero(
            (split == SPLIT_CODES[name])
            & rows.ingest_lib.isin(QUERY_LIBS[name]).to_numpy()
            & test_adduct
        )
        by_struct = pd.Series(cand).groupby(rows.ik14.to_numpy()[cand])
        for _, idx in by_struct:
            idx = idx.to_numpy()
            k = min(cfg.max_query_spectra, len(idx))
            is_query[rng.choice(idx, size=k, replace=False)] = True
    assign = pd.DataFrame(
        {"split": split, "is_query": is_query, "junk": junk_mask(rows, cfg.junk_ppm)}
    )
    info = {
        "config": asdict(cfg),
        "np_score_threshold": thr,
        "nplib_pool": len(pool),
        "nplib_eligible": int(ok.sum()),
    }
    return struct, assign, info


def leakage_report(rows: pd.DataFrame, assign: pd.DataFrame) -> dict:
    """Validation IK14s must never appear in rows with split == train."""
    val_ik = set(rows.ik14[assign.split.to_numpy() != 0])
    train_ik = set(rows.ik14[assign.split.to_numpy() == 0])
    q = assign.is_query.to_numpy()
    return {
        "val_ik14_in_train": len(val_ik & train_ik),
        "query_rows_in_train_split": int((q & (assign.split.to_numpy() == 0)).sum()),
        "val_structures_without_query": len(val_ik - set(rows.ik14[q])),
    }

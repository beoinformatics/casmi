"""Leakage checks on the built splits (python scripts/make_splits.py)."""

from pathlib import Path

import pandas as pd
import pytest

from casmi import splits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/splits"

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (OUT / "row_assign.parquet").exists(), reason="splits not built"),
]


@pytest.fixture(scope="module")
def built():
    rows = splits.load_rows(
        str(ROOT / "data/raw/train.parquet"), str(ROOT / "artifacts/train_ik14.parquet")
    )
    return (
        rows,
        pd.read_parquet(OUT / "row_assign.parquet"),
        pd.read_parquet(OUT / "structures.parquet"),
    )


def test_no_leakage(built):
    rows, assign, _ = built
    rep = splits.leakage_report(rows, assign)
    assert rep == {
        "val_ik14_in_train": 0,
        "query_rows_in_train_split": 0,
        "val_structures_without_query": 0,
    }


def test_splits_disjoint_and_sized(built):
    _, _, struct = built
    assert not struct.ik14.duplicated().any()
    n = struct.split.value_counts()
    assert n["np_tune"] == 125 and n["np_holdout"] == 125
    assert n["e180_holdout"] == 1000 and n["nplib_holdout"] == 1000


def test_queries_use_test_adducts_and_query_libs(built):
    rows, assign, _ = built
    q = rows[assign.is_query.to_numpy()]
    assert q.adduct.isin(splits.chem.TEST_ADDUCTS).all()
    code = {v: k for k, v in splits.SPLIT_CODES.items()}
    for s, g in q.groupby(assign.split[assign.is_query].to_numpy()):
        assert g.ingest_lib.isin(splits.QUERY_LIBS[code[s]]).all()
    assert q.groupby("ik14").size().max() <= 9

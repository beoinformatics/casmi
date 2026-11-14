import numpy as np
import pandas as pd
import pytest

from casmi.candidates.db import CandidateDB


@pytest.fixture
def db(tmp_path):
    rng = np.random.default_rng(0)
    mass = np.sort(rng.uniform(140, 1200, 5000))
    df = pd.DataFrame(
        {"ik14": [f"K{i:013d}" for i in range(5000)], "smiles": ["C"] * 5000, "mass": mass}
    )
    p = tmp_path / "db.parquet"
    df.to_parquet(p, row_group_size=300, index=False)
    return CandidateDB(str(p)), mass


def test_window_matches_bruteforce(db):
    d, mass = db
    for m in [140.0, 345.1, 777.7, 1199.9, 2000.0]:
        for ppm in [5, 500, 5000]:
            got = d.query(m, ppm=ppm)
            want = np.flatnonzero((mass >= m * (1 - ppm * 1e-6)) & (mass < m * (1 + ppm * 1e-6)))
            assert got.index.tolist() == want.tolist()
            assert np.allclose(got.mass.to_numpy(), mass[want])


def test_asymmetric_and_spanning_row_groups(db):
    d, mass = db
    got = d.query(600.0, lo_ppm=-100000, hi_ppm=50000)
    want = np.flatnonzero((mass >= 600 * 0.9) & (mass < 600 * 1.05))
    assert got.index.tolist() == want.tolist() and len(want) > 300
    assert d.count(600.0, lo_ppm=-100000, hi_ppm=50000) == len(want)


def test_empty(db):
    d, _ = db
    assert len(d.query(100.0, ppm=1)) == 0

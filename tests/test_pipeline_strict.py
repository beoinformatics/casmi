from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.pipeline import InputDataError, validate_test

TEST = Path("data/raw/test.parquet")
pytestmark = pytest.mark.skipif(not TEST.exists(), reason="needs data/raw/test.parquet")


@pytest.fixture(scope="module")
def test_df():
    return pd.read_parquet(TEST)


def test_stand_in_passes(test_df):
    s = validate_test(test_df)
    assert s["n_molecules"] == 400 and s["ce_unknown"] < 0.05


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.assign(adduct="[M+2H]2+"), "outside the 10 test adducts"),
        (lambda d: d.assign(instrument_type="Bruker"), "not recognised as timsTOF"),
        (lambda d: d.assign(instrument_type=None), "not recognised as timsTOF"),
        (lambda d: d.assign(collision_energy_ev=[np.array([])] * len(d)), "collision energy"),
        (lambda d: d.assign(ionization_mode="negative"), "polarity"),
        (lambda d: d.assign(precursor_mz=np.nan), "precursor"),
        (lambda d: d.drop(columns=["collision_energy_ev"]), "lacks columns"),
    ],
)
def test_bad_inputs_raise(test_df, mutate, msg):
    with pytest.raises(InputDataError, match=msg):
        validate_test(mutate(test_df.copy()))

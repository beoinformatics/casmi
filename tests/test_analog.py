"""Analog propagation: vote features and index masking (no data needed)."""

import numpy as np
import pandas as pd

from casmi.candidates.analog import AnalogIndex, vote, vote_features


def test_vote_features_orders_by_similarity_and_handles_bad_smiles():
    analogs = pd.Series({"A": 0.9, "B": 0.5})  # best first
    analog_smiles = ["c1ccccc1O", "CCCCCCCC"]  # phenol, octane
    cands = ["c1ccccc1OC", "CCCCCCCCC", "not_a_smiles"]  # anisole-like, nonane, junk
    v, top1, tmax = vote_features(cands, analogs, analog_smiles, power=4.0)
    assert v.shape == top1.shape == tmax.shape == (3,)
    assert v[0] > v[1]  # the phenol analog dominates the weights (0.9^4 vs 0.5^4)
    assert top1[0] > top1[1]  # Tanimoto to the best analog (phenol)
    assert tmax[1] >= top1[1]  # max over analogs is at least the top-1 value
    assert v[2] == top1[2] == tmax[2] == 0.0  # unparsable candidate scores nothing
    assert np.allclose(vote(cands, analogs, analog_smiles), v)


def test_vote_features_without_analogs_is_zero():
    v, top1, tmax = vote_features(["CCO"], pd.Series(dtype=float), [])
    assert v.tolist() == top1.tolist() == tmax.tolist() == [0.0]


def test_set_mask_pads_external_rows_and_excludes_structures():
    idx = AnalogIndex.__new__(AnalogIndex)
    idx.rows = np.array([0, 2, 5, 7])  # rows 5 and 7 are external-library spectra
    idx.ik14 = np.array(["K1", "K2", "K3", "K1"], dtype=object)
    idx.n_lib_rows, idx.n_main = 8, 4
    idx.set_mask(np.array([True, False, False, True]))  # train-only mask: row 2 masked
    assert idx.allowed.tolist() == [True, False, True, True]
    idx.set_mask(np.array([True, True, True, True]), exclude_ik14={"K1"})
    assert idx.allowed.tolist() == [False, True, True, False]

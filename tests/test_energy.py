import numpy as np
import pytest

from casmi.energy import cluster_peaks, energy_features, energy_groups, spearman


class FakeFragment:
    """depth by m/z: small fragments are deep, large ones shallow."""

    class cfg:
        precursor_gap = 0.5

    def explain(self, smiles, mz, precursor_mz, adduct):
        mz = np.asarray(mz)
        depth = np.where(mz > 200, 0, np.where(mz > 100, 1, 2))
        return depth, np.zeros(len(mz), dtype=int)


def test_energy_groups_picks_the_adduct_with_most_levels():
    add, idx = energy_groups(["[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+"], [20.0, 40.0, 30.0, 60.0])
    assert add == "[M+H]+" and idx == [0, 1, 3]
    assert energy_groups(["[M+H]+", "[M+H]+"], [20.0, 20.0]) == (None, [])


def test_cluster_peaks_first_appearance():
    s20 = (np.array([250.1, 150.0]), np.array([1.0, 0.1]))
    s40 = (np.array([250.1, 150.0, 80.0]), np.array([0.5, 1.0, 0.3]))
    mz, first, low = cluster_peaks([s20, s40], [20.0, 40.0])
    assert len(mz) == 3
    assert first.tolist() == [40.0, 20.0, 20.0]  # 80 appears only at 40 eV
    assert low[1] == 0.1 and low[2] == 1.0


def test_energy_features_order_and_low_share():
    frag = FakeFragment()
    # at 20 eV: big (shallow) fragments; at 40 eV also mid; at 60 eV small (deep) ones appear
    s20 = (np.array([250.0, 260.0, 270.0, 280.0]), np.array([1.0, 0.8, 0.6, 0.5]))
    s40 = (np.array([150.0, 160.0, 250.0, 260.0]), np.array([0.6, 0.5, 1.0, 0.7]))
    s60 = (np.array([60.0, 70.0, 150.0, 160.0]), np.array([1.0, 0.8, 0.5, 0.4]))
    r = energy_features(frag, "C", [s20, s40, s60], [400.0] * 3, ["[M+H]+"] * 3, [20.0, 40.0, 60.0])
    assert r["ce_order"] > 0.9  # deeper fragments appear at higher energy
    assert r["ce_low_share"] == pytest.approx(1.0)  # everything at 20 eV is depth 0
    r2 = energy_features(frag, "C", [s20], [400.0], ["[M+H]+"], [20.0])
    assert np.isnan(r2["ce_order"]) and np.isnan(r2["ce_low_share"])


def test_spearman_basic():
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 2, 3], [1, 2, 3]))

import numpy as np
import pytest

from casmi.models import featurize as F


@pytest.mark.parametrize(
    "name,fam",
    [
        ("timsTOF", "timstof"),
        ("Maxis II HD Q-TOF Bruker", "qtof"),
        ("LC-ESI-QTOF", "qtof"),
        ("qTof", "qtof"),
        ("ToF", "qtof"),
        ("Orbitrap", "orbitrap"),
        ("ESI-QFT", "orbitrap"),
        ("LC-ESI-ITFT", "orbitrap"),
        ("Q-Exactive Plus", "orbitrap"),
        ("Hybrid FT", "orbitrap"),
        ("LC-ESI-QQ", "qqq"),
        ("Quattro_QQQ:10eV", "qqq"),
        ("Linear Ion Trap", "iontrap"),
        ("LC-ESI-IT", "iontrap"),
        ("QIT", "iontrap"),
        (None, "other"),
        ("", "other"),
        ("FAB-EBEB", "other"),
    ],
)
def test_instrument_family(name, fam):
    assert F.instrument_family(name) == fam


def test_spectrum_features_padding_and_meta():
    mz = np.arange(100, 200, 1.0)
    it = np.linspace(0.01, 1, 100)
    f = F.spectrum_features(
        mz,
        it,
        301.0,
        "[M+H]+",
        "positive",
        [20.0, 40.0],
        "timsTOF",
        F.SpectrumFeatConfig(max_peaks=64),
    )
    assert f["peaks"].shape == (64, 2) and f["mask"].sum() == 64
    assert np.all(np.diff(f["peaks"][:, 0]) > 0)  # m/z order kept
    assert f["peaks"][:, 1].min() >= it[36] - 1e-6  # kept the 64 most intense
    assert f["ce"] == pytest.approx(30.0)
    assert f["adduct"] == F.ADDUCT_INDEX["[M+H]+"] and f["mode"] == 0
    assert f["instrument"] == F.INSTRUMENTS.index("timstof")
    assert f["neutral_mass"] == pytest.approx(301.0 - 1.007276, abs=1e-3)


def test_spectrum_features_short_and_unknowns():
    f = F.spectrum_features([150.0], [1.0], 300.0, "[M+H-Weird]+", "negative", None, None)
    assert f["mask"].sum() == 1 and f["adduct"] == F.ADDUCT_INDEX["other"]
    assert f["ce"] == -1.0 and f["mode"] == 1 and np.isnan(f["neutral_mass"])


def test_fingerprint_roundtrip_and_stereo_free():
    a = F.fingerprint("C[C@H](N)C(=O)O")
    b = F.fingerprint("CC(N)C(=O)O")
    assert a.shape == (256,) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    bits = F.unpack(a)
    assert bits.shape == (2048,) and 0 < bits.sum() < 50
    assert F.fingerprint("not_smiles") is None

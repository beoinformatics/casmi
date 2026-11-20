import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import count_model as cm  # noqa: E402


def test_one_fragment_one_unit():
    t = cm.frag_table("OCC(=O)c1ccccc1", 2, 6000)
    assert t is not None and (t[1] > 0).all()
    for iso in (True, False):
        mz, wt = cm.sticks(t, 1.0, cm.H_PEAKED, iso, (1.0, 1.0))
        assert np.isclose(wt.sum(), len(t[0]))  # each fragment carries exactly one unit


def test_isotope_share_grows_with_carbons():
    t = (
        np.array([100.0, 200.0]),
        np.array([1, 1]),
        np.array([2, 12]),
        np.array([4, 10]),
        np.array([0, 0]),
        np.array([0, 0]),
        np.ones(2),
        np.ones(2),
    )
    mz, wt = cm.sticks(t, 1.0, np.array([0, 0, 0, 1, 0, 0, 0.0]), True, (1.0, 1.0))
    m1 = wt[np.isclose(mz, 100 + cm.M_PROTON + cm.D13C)]
    m2 = wt[np.isclose(mz, 200 + cm.M_PROTON + cm.D13C)]
    assert m2[0] > m1[0] > 0


def test_cosine_perfect_match():
    t = cm.frag_table("OCC(=O)c1ccccc1", 1, 6000)
    smz, swt = cm.sticks(t, 1.0, cm.H_PEAKED, False, (1.0, 0.0))
    sel = smz >= cm.LOW
    s = cm.cos_score(smz[sel], np.sqrt(swt[sel]), smz, swt, 200.0)
    assert s > 0.9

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


def test_trend_score_prefers_matching_breakdown_curve():
    # one peak at 100 whose share rises with CE; a candidate predicting the rise scores higher
    mz = np.array([100.0, 150.0])
    series_obs = [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2)]

    def series(pred):
        return [
            (300.0, ce, mz, np.array(o), mz, np.array(p), 300.0)
            for ce, o, p in zip((20, 40, 60), series_obs, pred, strict=True)
        ]

    good = cm.trend_score(series([(0.1, 0.9), (0.4, 0.6), (0.7, 0.3)]))
    bad = cm.trend_score(series([(0.7, 0.3), (0.4, 0.6), (0.1, 0.9)]))
    assert good > 0.9 and bad < -0.9
    assert np.isnan(cm.trend_score(series([(0.5, 0.5)] * 3)[:1]))


def test_likelihood_penalises_missing_and_unexplained_peaks():
    mz = np.array([100.0, 150.0, 200.0])
    it = np.sqrt(np.array([1.0, 1.0, 1.0]))
    exact = cm.ll_scores(mz, it, mz.copy(), np.ones(3), 300.0)
    # same three ions plus 300 predicted ions that are absent: density at the observed peaks drops
    extra = np.linspace(60, 290, 300)
    spread = cm.ll_scores(mz, it, np.concatenate([mz, extra]), np.ones(303), 300.0)
    # only two of the three observed peaks explained
    partial = cm.ll_scores(mz, it, mz[:2].copy(), np.ones(2), 300.0)
    for key in exact:
        assert exact[key] > spread[key]
        assert exact[key] > partial[key]

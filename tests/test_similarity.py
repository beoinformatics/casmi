import numpy as np

from casmi.similarity import aligned, entropy_similarity, log_likelihood


def test_aligned_and_scores():
    mz, it = np.array([100.0, 150.0, 200.0]), np.sqrt(np.array([0.5, 0.3, 0.2]))
    obs, pred = aligned(mz, it, mz.copy(), np.array([0.5, 0.3, 0.2]), 300.0)
    assert np.allclose(obs, pred)
    assert abs(entropy_similarity(obs, pred) - 1) < 1e-9
    # disjoint prediction: similarity 0, likelihood at the floor
    obs, pred = aligned(mz, it, np.array([120.0, 170.0]), np.array([0.6, 0.4]), 300.0)
    assert len(obs) == 5 and obs[3:].sum() == 0 and pred[:3].sum() == 0
    assert abs(entropy_similarity(obs, pred)) < 1e-9
    assert abs(log_likelihood(obs, pred) - np.log(1e-3)) < 1e-9
    # partial match lies in between
    obs, pred = aligned(mz, it, np.array([100.0, 170.0]), np.array([0.6, 0.4]), 300.0)
    assert 0 < entropy_similarity(obs, pred) < 1

def test_combine_scores_equal_weight_zsum_keeps_first_scale():
    import numpy as np

    from casmi.candidates.learned import combine_scores

    rng = np.random.default_rng(0)
    a, b = rng.normal(5, 2, 50), rng.normal(-1, 0.1, 50)
    c = combine_scores(a, b)
    assert np.isclose(c.mean(), a.mean()) and np.isclose(c.std(), a.std())
    za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    assert np.array_equal(np.argsort(c), np.argsort(za + zb))  # same order as the z-sum
    assert np.array_equal(combine_scores(a, np.ones(50)), a)  # flat second score: no change

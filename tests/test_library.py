import numpy as np
import pytest

from casmi.candidates.library import cosine_greedy


def a(*x):
    return np.array(x, dtype=np.float64)


def test_identical_is_one():
    mz, it = a(100, 150, 200), a(1, 0.5, 0.2)
    assert cosine_greedy(mz, it, mz, it) == pytest.approx(1.0)


def test_disjoint_is_zero_and_empty():
    assert cosine_greedy(a(100), a(1), a(200), a(1)) == 0.0
    assert cosine_greedy(a(), a(), a(200), a(1)) == 0.0


def test_tolerance():
    assert cosine_greedy(a(100.0), a(1), a(100.009), a(1), tol=0.01) == pytest.approx(1.0)
    assert cosine_greedy(a(100.0), a(1), a(100.02), a(1), tol=0.01) == 0.0


def test_greedy_conflict_each_peak_once():
    # two query peaks within tol of one library peak: only the better product counts
    s = cosine_greedy(a(100.0, 100.005), a(1.0, 0.5), a(100.003), a(1.0), tol=0.01)
    assert s == pytest.approx(1.0 / np.sqrt(1.25))


def test_matches_bruteforce_random():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m1 = np.sort(rng.choice(np.arange(50, 300, 0.005), 30, replace=False))
        m2 = np.sort(np.concatenate([m1[:15] + rng.normal(0, 0.003, 15), rng.uniform(50, 300, 15)]))
        i1, i2 = rng.random(30), rng.random(30)
        # brute force greedy
        pairs = sorted(
            (
                (i1[p] * i2[q], p, q)
                for p in range(30)
                for q in range(30)
                if abs(m1[p] - m2[q]) <= 0.01
            ),
            reverse=True,
        )
        u1, u2, s = set(), set(), 0.0
        for v, p, q in pairs:
            if p not in u1 and q not in u2:
                u1.add(p), u2.add(q)
                s += v
        want = s / (np.linalg.norm(i1) * np.linalg.norm(i2))
        assert cosine_greedy(m1, i1, m2, i2) == pytest.approx(want)


def test_adduct_shift_aligns_sodiated_fragments():
    """[M+Na]+ query vs [M+H]+ reference of the same structure: fragments that keep Na+ sit
    Na - H higher; the shifted cosine finds them, the plain cosine does not (7 Dec)."""
    import numpy as np

    from casmi.candidates.library import carrier_shifts, cosine_greedy, multi_shift_cosine

    ref_mz = np.array([100.0, 150.0, 200.0])
    it = np.array([1.0, 0.8, 0.6])
    na_h = 22.989769 - 0.000548580 - 1.007276
    q_mz = ref_mz + na_h
    shifts = [0.0, *carrier_shifts("[M+Na]+", "[M+H]+", 323.0, 301.0)]
    assert cosine_greedy(q_mz, it, ref_mz, it, 0.01) < 0.01
    assert multi_shift_cosine(q_mz, it, ref_mz, it, shifts, 0.01) > 0.99
    # same adduct: only the zero shift, nothing changes
    assert carrier_shifts("[M+H]+", "[M+H]+", 301.0, 301.0) == [0.0]

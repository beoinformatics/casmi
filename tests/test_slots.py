import numpy as np

from casmi.candidates.slots import diversify
from casmi.models.data import tanimoto_packed


def _fp(bits: list[int]) -> np.ndarray:
    a = np.zeros(2048, dtype=np.uint8)
    a[bits] = 1
    return np.packbits(a)


def test_lambda_zero_is_plain_ranking():
    scores = np.array([0.1, 0.9, 0.5])
    fps = np.stack([_fp([1, 2]), _fp([3, 4]), _fp([5, 6])])
    assert diversify(scores, fps, 0.0, 2).tolist() == [1, 2]
    assert diversify(scores, fps, 0.0, 10).tolist() == [1, 2, 0]


def test_near_duplicate_of_the_leader_is_demoted():
    # candidates 0 and 1 are near-identical (isomers), 2 is a different scaffold with a lower score
    a = _fp(list(range(0, 40)))
    b = _fp(list(range(0, 38)) + [100, 101])
    c = _fp(list(range(500, 540)))
    fps = np.stack([a, b, c])
    assert tanimoto_packed(a, fps[None, 1])[0] > 0.9
    scores = np.array([1.0, 0.9, 0.3])
    plain = diversify(scores, fps, 0.0, 3).tolist()
    assert diversify(scores, fps, 1.0, 3).tolist() == [0, 1, 2]  # mild lambda: score wins
    div = diversify(scores, fps, 5.0, 3).tolist()
    assert plain == [0, 1, 2]
    assert div == [0, 2, 1]  # the different scaffold takes slot 2, the isomer slot 3
    assert sorted(div) == [0, 1, 2]  # nothing lost


def test_unknown_fingerprints_do_not_penalise():
    fps = np.stack([_fp([1, 2]), np.zeros(256, np.uint8), np.zeros(256, np.uint8)])
    out = diversify(np.array([0.9, 0.8, 0.7]), fps, 1.0, 3).tolist()
    assert out == [0, 1, 2]

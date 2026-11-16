import numpy as np

from casmi.candidates.fpstore import ChunkedFP, ChunkedFPWriter, load_fp


def test_chunked_fp_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    rows = [rng.integers(0, 256, size=(n, 8), dtype=np.uint8) for n in (1000, 1000, 517)]
    w = ChunkedFPWriter(tmp_path / "fp", 8, {"radius": 2, "n_bits": 64})
    for r in rows:
        w.write(r)
    w.close()
    ref = np.concatenate(rows)
    fp = load_fp(tmp_path / "fp")
    assert isinstance(fp, ChunkedFP)
    assert len(fp) == 2517 and fp.shape == (2517, 8)
    # contiguous, crossing a chunk edge
    assert np.array_equal(fp.rows(990, 1010), ref[990:1010])
    assert np.array_equal(fp[990:1010], ref[990:1010])
    # fancy indexing: dense window, sparse scatter, unsorted, single row
    idx = np.array([5, 999, 1000, 1001, 2516])
    assert np.array_equal(fp[idx], ref[idx])
    sparse = np.array([2500, 3, 1500, 1001])
    assert np.array_equal(fp[sparse], ref[sparse])
    assert np.array_equal(fp[np.array(7)], ref[7])
    assert fp[np.array([], int)].shape == (0, 8)

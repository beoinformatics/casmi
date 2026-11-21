from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from casmi import io

MZ = np.array([50.0, 100.0, 150.0, 200.0, 305.0])
IT = np.array([0.0005, 1.0, 0.25, 0.04, 0.5])
PREC = 300.0


def test_default_filters_and_sqrt():
    mz, it = io.preprocess(MZ, IT, PREC, io.PreprocessConfig())
    # 50 removed by intensity floor, 305 removed (> precursor + 2)
    assert mz.tolist() == [100.0, 150.0, 200.0]
    assert it == pytest.approx(np.sqrt([1.0, 0.25, 0.04]))
    assert mz.dtype == np.float32


def test_renormalise_after_precursor_removal():
    cfg = io.PreprocessConfig(min_rel_intensity=0.0, transform="none")
    mz, it = io.preprocess([100.0, 400.0], [0.5, 1.0], PREC, cfg)
    assert mz.tolist() == [100.0] and it.tolist() == [1.0]


def test_top_n_keeps_most_intense_in_mz_order():
    cfg = io.PreprocessConfig(top_n=2, transform="none", max_above_precursor_da=None)
    mz, it = io.preprocess(MZ, IT, PREC, cfg)
    assert mz.tolist() == [100.0, 305.0]


def test_l2_and_none():
    cfg = io.PreprocessConfig(normalize="l2", transform="none", min_rel_intensity=0.0)
    _, it = io.preprocess(MZ, IT, PREC, cfg)
    assert np.linalg.norm(it) == pytest.approx(1.0)
    cfg = io.PreprocessConfig(
        max_above_precursor_da=None,
        min_rel_intensity=0,
        top_n=None,
        transform="none",
        normalize=None,
    )
    mz, it = io.preprocess(MZ, IT, PREC, cfg)
    assert mz.tolist() == MZ.tolist() and it == pytest.approx(IT)


def test_empty_and_all_filtered():
    for m, i in [([], []), ([500.0], [1.0])]:
        mz, it = io.preprocess(m, i, PREC, io.PreprocessConfig())
        assert mz.size == 0 and it.size == 0


def test_bad_options():
    with pytest.raises(ValueError):
        io.preprocess(MZ, IT, PREC, io.PreprocessConfig(transform="cube"))


def test_config_hash_stable():
    assert io.PreprocessConfig().hash() == io.PreprocessConfig().hash()
    assert io.PreprocessConfig().hash() != io.PreprocessConfig(top_n=100).hash()


TRAIN = Path(__file__).resolve().parents[1] / "data/raw/train.parquet"


@pytest.mark.data
@pytest.mark.skipif(not TRAIN.exists(), reason="train.parquet missing")
def test_read_rows_matches_full_read():
    rows = np.array([131073, 5, 131071, 262144 + 7])  # spans 3 row groups, unsorted
    got = io.read_rows(str(TRAIN), rows, ["precursor_mz", "ms2_mzs"])
    pf = pq.ParquetFile(TRAIN)
    full = pf.read_row_groups([0, 1, 2], columns=["precursor_mz"]).to_pandas()
    assert got.index.tolist() == rows.tolist()
    assert got.precursor_mz.tolist() == full.precursor_mz.iloc[rows].tolist()


def test_low_precision_detects_rounded_masses():
    import numpy as np

    from casmi.io import low_precision

    assert low_precision(np.float32([138.3, 96.1, 84.3, 69.1]))
    assert low_precision(np.float32([138.05, 96.04, 84.04]))
    assert not low_precision([138.0550, 96.0443, 84.0444, 69.0335])


def test_low_signal_flags_flat_crowded_spectra():
    import numpy as np

    from casmi.io import low_signal

    rng = np.random.default_rng(0)
    assert low_signal(rng.uniform(0.1, 0.2, 400))  # hair-cut: many similar small peaks
    clean = np.concatenate([[1.0, 0.6, 0.3], rng.uniform(0.0, 0.02, 80)])
    assert not low_signal(clean)
    assert not low_signal(rng.uniform(0.1, 0.2, 20))  # too few peaks to judge

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_proton_labels import fragment_pairs, side_intensity  # noqa: E402

from casmi.formula import M_PROTON  # noqa: E402


def test_fragment_pairs_cover_bridge_bonds():
    # N-ethylacetamide: CC(=O)NCC, 5 bonds, all bridges (C=O included), no rings
    pairs = fragment_pairs("CC(=O)NCC")
    assert len(pairs) == 5
    for _u, _v, n_a, ma, mb, fa, fb, _order in pairs:
        assert ma > 0 and mb > 0 and n_a >= 1
        assert abs((ma + mb) - 87.0684) < 0.01  # the two sides sum to the molecule's mass
        assert fa and fb


def test_side_intensity_matches_protonated_fragment():
    pairs = fragment_pairs("CC(=O)NCC")
    # pick the amide C-N cleavage: fragments acetyl (43.0184) and ethylamine side (44.0500)
    ma = [p[3] for p in pairs if abs(p[3] - 43.018) < 0.01 or abs(p[4] - 43.018) < 0.01]
    assert ma, "acetyl fragment expected"
    mz = np.array([44.0495 + M_PROTON, 100.0])  # ethylamine side keeps the proton
    it = np.array([1.0, 0.2])
    assert side_intensity(mz, it, 44.0495, 1.0) == 1.0
    assert side_intensity(mz, it, 43.0184, 1.0) == 0.0
    assert side_intensity(mz, it, 60.0, 1.0) == 0.0  # nothing near m/z 61

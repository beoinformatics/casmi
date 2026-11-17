import numpy as np

from casmi.formula import M_PROTON
from casmi.fragment import FragmentScorer


class FakeProton:
    """Says the fragment containing nitrogen keeps the charge with probability 0.9."""

    def prob(self, pairs, mode, bond_orders, ces):
        return np.array([0.9 if "N" in a else 0.1 for a, _ in pairs])


def test_charge_weighting_changes_share_and_reports_charge():
    smi = (
        "CC(=O)NCC"  # N-ethylacetamide; amide C-N cut: acetyl (43.018) vs ethylamine side (44.050)
    )
    pmz = 87.0684 + M_PROTON
    amine_peak = 44.0500 + M_PROTON  # the N side keeps the proton
    acetyl_peak = 43.0184 + M_PROTON  # the O side keeps the proton
    plain = FragmentScorer()
    charged = FragmentScorer(proton=FakeProton())
    for peak, expect_charge in ((amine_peak, 0.9), (acetyl_peak, 0.1)):
        mz, it = np.array([peak]), np.array([1.0])
        r0 = plain.score_spectrum(smi, mz, it, pmz, "[M+H]+")
        r1 = charged.score_spectrum(smi, mz, it, pmz, "[M+H]+", ce=30.0)
        assert r0["share"] == 1.0 and np.isnan(r0["charge"])
        assert abs(r1["charge"] - expect_charge) < 1e-6
        # share_w stays unmixed; share_p multiplies the depth-1 weight by 2 * P(side keeps charge)
        assert abs(r1["share_w"] - r0["share_w"]) < 1e-9
        assert abs(r1["share_p"] - r0["share_w"] * 2 * expect_charge) < 1e-6
    agg = charged.score(
        smi, [(np.array([amine_peak]), np.array([1.0]))], [pmz], ["[M+H]+"], ces=[30.0]
    )
    assert abs(agg["charge"] - 0.9) < 1e-6

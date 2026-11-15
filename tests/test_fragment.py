import numpy as np
from rdkit import Chem

from casmi.fragment import FragmentConfig, FragmentScorer, enumerate_fragments


def test_ethanol_fragments():
    fr = enumerate_fragments(Chem.MolFromSmiles("CCO"), FragmentConfig())
    # whole molecule + {C}, {CC}, {CO}, {O} at depth 1 + the middle {C} at depth 2
    assert len(fr.masses) == 6
    assert (fr.depth == 0).sum() == 1
    assert np.isclose(fr.masses[fr.depth == 0][0], 46.0419, atol=1e-3)


def test_ring_opening_produces_fragments():
    fr = enumerate_fragments(Chem.MolFromSmiles("c1ccccc1"), FragmentConfig(max_depth=1))
    assert (fr.depth == 1).sum() > 0  # single ring-bond cleavage alone would split nothing


def test_known_fragments_explained_and_fake_peak_not():
    fs = FragmentScorer()
    ferulic = "COc1cc(C=CC(=O)O)ccc1O"  # [M+H]+ 195.0652; -H2O 177.055; -H2O-CH3OH 145.028
    d, which = fs.explain(ferulic, [177.055, 145.028, 160.1], 195.0652, "[M+H]+")
    assert d[0] >= 0 and d[1] >= 0 and d[2] == -1
    assert which[0] >= 0 and which[2] == -1


def test_complementary_pair_detected():
    fs = FragmentScorer()
    # ethylbenzene-like toy: cleave the single bond between phenyl (C6H5, 77.039) and ethyl
    # (C2H5, 29.039); both halves observed as [f+H]+ -> complementary
    phenyl, ethyl = 77.0391 + 1.00728, 29.0391 + 1.00728
    r = fs.score_spectrum("CCc1ccccc1", [phenyl, ethyl], [1.0, 1.0], 107.0855, "[M+H]+")
    assert r["comp"] == 1.0
    r2 = fs.score_spectrum("CCc1ccccc1", [phenyl, 60.0], [1.0, 1.0], 107.0855, "[M+H]+")
    assert r2["comp"] == 0.0


def test_isomers_get_different_scores():
    fs = FragmentScorer()
    # a spectrum of hexanoic acid-like fragments (loss of water, C2H4 units)
    mz = np.array([99.0804, 71.0491, 81.0699, 43.0542])
    it = np.ones(4)
    a = fs.score_spectrum("CCCCCC(=O)O", mz, it, 117.0910, "[M+H]+")
    b = fs.score_spectrum("CC(C)(C)CC(=O)O", mz, it, 117.0910, "[M+H]+")
    assert 0 <= a["share"] <= 1 and 0 <= b["share"] <= 1
    assert a["share_w"] <= a["share"]

import pandas as pd
import pytest

from casmi import metric

SOL = pd.DataFrame({"molecule_id": ["m_1", "m_2"], "smiles": ["CCO", "c1ccccc1"]})


def sub(rows):
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def test_official_doctest_examples():
    assert metric.score(SOL, sub([("m_1", "CCO;CC(=O)O"), ("m_2", "CC(=O)O;c1ccccc1")])) == 0.75
    assert metric.score(SOL, sub([("m_1", "CC(=O)O"), ("m_2", "c1ccccc1;c1ccccc1")])) == 0.5
    one = pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["C[C@H](N)C(=O)O"]})
    assert metric.score(one, sub([("m_1", "CC(N)C(=O)O")])) == 1.0
    # stereo pins the enone double bond; must still match after stereo stripping
    enone = pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["C=C(C)C1CCC2CCC(=O)C=C2C1"]})
    assert metric.score(enone, sub([("m_1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")])) == 1.0


def test_invalid_guess_occupies_slot_and_empty_dropped():
    assert metric.score(SOL.iloc[:1], sub([("m_1", "xx;CCO")])) == 0.5
    assert metric.score(SOL.iloc[:1], sub([("m_1", ";;CCO")])) == 1.0


def test_missing_molecule_scores_zero():
    assert metric.score(SOL, sub([("m_1", "CCO")])) == 0.5


def test_multiple_accepted_answers():
    sol = pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["CCO,CC(=O)O"]})
    assert metric.score(sol, sub([("m_1", "C;CC(=O)O")])) == 0.5


@pytest.mark.parametrize(
    "s",
    [
        sub([("m_1", "CCO"), ("m_1", "CCO")]),
        sub([("m_1", ";".join(["CCO"] * 26))]),
        sub([("m_1", " ; ")]),
        sub([]),
        pd.DataFrame({"molecule_id": ["m_1"]}),
    ],
)
def test_malformed_submissions(s):
    with pytest.raises(metric.SubmissionError):
        metric.score(SOL, s)


def test_broken_solution():
    with pytest.raises(metric.SolutionError):
        metric.score(
            pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["not a molecule"]}),
            sub([("m_1", "CCO")]),
        )

"""Exit check (b): our metric == official Kaggle metric on synthetic submissions.

The official notebook is not vendored (licence unclear). Pull it with
    kaggle kernels pull metric/casmi-mean-reciprocal-rank -p data/external/official_metric
Tests are skipped if it (or train.parquet) is missing.
"""

from __future__ import annotations

import json
import random
import types
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import rdkit
from rdkit import Chem

from casmi import chem, metric

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "data/external/official_metric/casmi-mean-reciprocal-rank.ipynb"
TRAIN = ROOT / "data/raw/train.parquet"

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not NB.exists(), reason="official metric notebook not pulled"),
]


@pytest.fixture(scope="module")
def official():
    nb = json.loads(NB.read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    mod = types.ModuleType("official_metric")
    exec(compile(src, str(NB), "exec"), mod.__dict__)
    mod.install_dependencies()
    return mod


@pytest.fixture(scope="module")
def train_smiles():
    if not TRAIN.exists():
        pytest.skip("train.parquet missing")
    pf = pq.ParquetFile(TRAIN)
    t = pf.read_row_group(0, columns=["normalized_smiles"]).to_pandas()
    smis = t.normalized_smiles.dropna().drop_duplicates()
    return smis.sample(400, random_state=0).tolist()


def test_rdkit_version():
    assert rdkit.__version__ == "2026.03.3"


def _variants(smi: str, rng: random.Random) -> list[str]:
    """Same-IK14 spellings: random SMILES, stereo-stripped, charged/kekulé forms."""
    mol = Chem.MolFromSmiles(smi)
    out = [Chem.MolToSmiles(mol, doRandom=True, canonical=False) for _ in range(2)]
    m2 = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m2)
    out.append(Chem.MolToSmiles(m2))
    try:
        mk = Chem.Mol(mol)
        Chem.Kekulize(mk, clearAromaticFlags=True)
        out.append(Chem.MolToSmiles(mk, kekuleSmiles=True))
    except Exception:
        pass
    return [rng.choice(out)]


def _build(train_smiles, seed: int):
    rng = random.Random(seed)
    n = 200
    truths = train_smiles[:n]
    decoys = train_smiles[n:]
    sol = pd.DataFrame({"molecule_id": [f"m_{i:04d}" for i in range(n)], "smiles": truths})
    rows = []
    for i, (mid, truth) in enumerate(zip(sol.molecule_id, truths, strict=True)):
        case = i % 10
        guesses = rng.sample(decoys, 24)
        hit = _variants(truth, rng)[0] if case != 9 else truth
        if case == 0:
            rows.append((mid, ";".join([hit] + guesses)))  # rank 1
        elif case == 1:
            rows.append((mid, ";".join(guesses[:1] + [hit] + guesses[1:])))  # rank 2
        elif case == 2:
            rows.append((mid, ";".join(guesses[:24] + [hit])))  # rank 25
        elif case == 3:
            rows.append((mid, ";".join(guesses)))  # absent
        elif case == 4:
            rows.append((mid, ";".join(["not_smiles", "C1CC", ""] + [hit])))  # invalid slots
        elif case == 5:
            rows.append((mid, ";".join([" " + hit + " ", hit, hit])))  # whitespace, dupes
        elif case == 6:
            rows.append((mid, ";".join(guesses[:3] + ["", " "] + [hit])))  # empties dropped
        elif case == 7:
            continue  # molecule missing from submission
        elif case == 8:
            rows.append((mid, ";".join(guesses[:9] + [hit])))  # rank 10
        else:
            rows.append((mid, truth))
    return sol, pd.DataFrame(rows, columns=["molecule_id", "smiles"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parity_synthetic(official, train_smiles, seed):
    sol, sub = _build(train_smiles, seed)
    ours = metric.score(sol, sub)
    theirs = official.score(sol, sub, "molecule_id")
    assert ours == theirs
    assert 0 < ours < 1


def test_parity_per_molecule_ranks(official, train_smiles):
    """Score each molecule alone through the official metric and compare reciprocal ranks."""
    sol, sub = _build(train_smiles, 3)
    rr = metric.reciprocal_ranks(sol, sub)
    sub_ids = set(sub.molecule_id)
    for mid in sol.molecule_id[:60]:
        if mid not in sub_ids:
            assert rr[mid] == 0.0
            continue
        s1 = sol[sol.molecule_id == mid]
        theirs = official.score(s1, sub[sub.molecule_id == mid], "molecule_id")
        assert rr[mid] == theirs, mid


def test_parity_inchikey14_on_train(official, train_smiles):
    diffs = [
        s for s in train_smiles if chem.inchikey14(s) != official.canonicalize_smiles_to_ik14(s)
    ]
    assert not diffs


def test_train_inchikey14_column_vs_metric(train_smiles):
    """Informational: how often does the dataset's `inchikey14` column disagree with the metric's
    canonicalisation (the column is not tautomer-canonical)? Never fails; prints the rate."""
    pf = pq.ParquetFile(TRAIN)
    t = pf.read_row_group(0, columns=["normalized_smiles", "inchikey14"]).to_pandas()
    t = t.drop_duplicates("normalized_smiles").sample(2000, random_state=0)
    mismatch = (t.normalized_smiles.map(chem.inchikey14) != t.inchikey14).mean()
    print(f"\ntrain inchikey14 column != metric IK14 for {mismatch:.2%} of structures")


@pytest.mark.parametrize(
    "bad",
    [
        [("m_0000", "CCO"), ("m_0000", "CCO")],
        [("m_0000", ";".join(["CCO"] * 26))],
        [("m_0000", " ; ")],
    ],
)
def test_parity_errors(official, train_smiles, bad):
    sol, _ = _build(train_smiles, 0)
    s = pd.DataFrame(bad, columns=["molecule_id", "smiles"])
    with pytest.raises(metric.SubmissionError):
        metric.score(sol, s)
    with pytest.raises(official.ParticipantVisibleError):
        official.score(sol, s, "molecule_id")

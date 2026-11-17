import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.models.proton import ProtonConfig, ProtonModel, context, frag_fingerprint


def test_fragment_fingerprint_handles_broken_aromatics():
    assert frag_fingerprint("CC(N)=O", 256).sum() > 0
    assert frag_fingerprint("c1ccccc1C", 256).sum() > 0  # whole rings survive depth-1 cuts
    assert frag_fingerprint("ccc", 256).sum() >= 0  # a partial aromatic chain must not raise
    assert frag_fingerprint("not a smiles", 256).sum() == 0


def test_model_is_antisymmetric():
    torch.manual_seed(0)
    m = ProtonModel(ProtonConfig(n_bits=64, hidden=16)).eval()
    fa, fb = torch.rand(5, 64), torch.rand(5, 64)
    c = torch.from_numpy(np.stack([context("positive", 1, 30.0)] * 5))
    assert torch.allclose(m(fa, fb, c), -m(fb, fa, c), atol=1e-6)


def test_training_script_runs(tmp_path: Path):
    rng = np.random.default_rng(0)
    # amine side keeps the proton: 40 rows of a toy pattern the model must fit
    rows = []
    for _ in range(40):
        amine_first = rng.random() < 0.5
        fa, fb = ("CCN", "CC=O") if amine_first else ("CC=O", "CCN")
        ia, ib = (1.0, 0.0) if amine_first else (0.0, 1.0)
        rows.append(
            {
                "smiles": "CC(=O)NCC",
                "mode": "positive",
                "ce": 30.0,
                "bond_order": 1.0,
                "frag_a": fa,
                "frag_b": fb,
                "mass_a": 44.05 if amine_first else 43.02,
                "mass_b": 43.02 if amine_first else 44.05,
                "i_a": ia,
                "i_b": ib,
            }
        )
    labels = tmp_path / "labels.parquet"
    pd.DataFrame(rows).to_parquet(labels, index=False)
    out = tmp_path / "model"
    r = subprocess.run(
        [
            sys.executable,
            "scripts/train_proton.py",
            "--labels",
            str(labels),
            "--out",
            str(out),
            "--epochs",
            "3",
            "--n-bits",
            "128",
            "--hidden",
            "16",
            "--holdout",
            "0.0",
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out / "model.pt").exists() and (out / "config.json").exists()


def test_cleavage_prob_training_script_runs(tmp_path: Path):
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(60):
        observed = rng.random() < 0.5
        rows.append(
            {
                "smiles": "CC(=O)NCC",
                "mode": "positive",
                "ce": 30.0,
                "bond_order": 1.0,
                "frag_a": "CCN" if observed else "C",
                "frag_b": "CC=O" if observed else "CCNC(C)=O",
                "i_a": 0.8 if observed else 0.0,
                "i_b": 0.0,
            }
        )
    labels = tmp_path / "labels_all.parquet"
    pd.DataFrame(rows).to_parquet(labels, index=False)
    out = tmp_path / "model"
    r = subprocess.run(
        [
            sys.executable,
            "scripts/train_cleave_prob.py",
            "--labels",
            str(labels),
            "--out",
            str(out),
            "--epochs",
            "2",
            "--n-bits",
            "128",
            "--hidden",
            "16",
            "--holdout",
            "0.0",
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out / "model.pt").exists()

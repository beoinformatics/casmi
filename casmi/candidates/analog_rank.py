"""Learned analog ranker (2026-11-29): the final window order from model terms + analog evidence.

Idea (public 0.488 engine, ideas only): analog evidence enters a learned ranker as features (the
ranker learns when to trust it) instead of a fixed-weight vote. No library-hit features and no
"hits first" rule: library structures stay in the window and are ranked like every candidate.
Self-exclusion: a candidate gets no analog credit from its own spectra (training silences the
answer's spectra, so self-matches would otherwise teach "own analog => wrong"); analog evidence
is neighbours only, identical in training and inference.

Training: scripts/train_analog_ranker.py on cached 026r windows (c1 and c2-far cells). Inference:
LearnedRanker with cfg ``analog_ranker`` = model directory (model.txt, features.json); needs the
analog index (cfg ``analog_vote``; vote_weight 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

AN = ["mean", "wmax1", "wmax3", "wmax6", "top1", "tmax"]
FEATURES = ["z_final", "sim1", "sim2", "phys", "fw", "n_spec", "frac_neg", *AN, "best_sim",
            "n_an", *[f"z_{f}" for f in AN]]  # fmt: skip

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(smiles) -> list:
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(_GEN.GetFingerprint(m) if m is not None else None)
    return out


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2 or np.nanstd(v) == 0:
        return np.zeros(len(v))
    return np.where(ok, (v - np.nanmean(v)) / np.nanstd(v), 0.0)


def tanimoto_matrix(cfp: list, afp: list) -> np.ndarray:
    T = np.zeros((len(cfp), len(afp)))
    ok = [j for j, f in enumerate(afp) if f is not None]
    if not ok:
        return T
    sub = [afp[j] for j in ok]
    for i, c in enumerate(cfp):
        if c is not None:
            T[i, ok] = DataStructs.BulkTanimotoSimilarity(c, sub)
    return T


def features(win: pd.DataFrame, an_ik14, an_sim, T: np.ndarray, modes) -> pd.DataFrame:
    """win: ik14, final, sim1, sim2, phys, fw (one row per candidate); analogs best first
    (an_ik14, an_sim); T: Tanimoto candidates x analogs. Returns the FEATURES frame."""
    g = pd.DataFrame(index=range(len(win)))
    g["z_final"] = _z(win.final.to_numpy(float))
    for c in ("sim1", "sim2", "phys", "fw"):
        g[c] = win[c].to_numpy(float) if c in win else np.nan
    g["n_spec"] = len(modes)
    g["frac_neg"] = float(np.mean([str(m) == "negative" for m in modes])) if len(modes) else 0.0
    s = np.asarray(an_sim, float)
    T = np.array(T, float, copy=True)
    if len(s):
        own = win.ik14.to_numpy()[:, None] == np.asarray(an_ik14, dtype=object)[None, :]
        T[own] = 0.0  # self-exclusion
        w4 = s**4
        g["mean"] = (T * w4).sum(1) / w4.sum()
        for p in (1, 3, 6):
            g[f"wmax{p}"] = (T * s**p).max(1)
        g["top1"] = T[:, 0]
        g["tmax"] = T.max(1)
    else:
        for f in AN:
            g[f] = 0.0
    g["best_sim"] = s[0] if len(s) else 0.0
    g["n_an"] = len(s)
    for f in AN:
        g[f"z_{f}"] = _z(g[f].to_numpy(float))
    return g[FEATURES]


class AnalogRanker:
    def __init__(self, path: str):
        import lightgbm as lgb

        d = Path(path)
        self.booster = lgb.Booster(model_file=str(d / "model.txt"))
        meta = json.loads((d / "features.json").read_text())
        assert meta["features"] == FEATURES, "analog ranker feature list differs"

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X.to_numpy(float))

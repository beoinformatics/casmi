"""Learned library-trust ranker (2026-11-29): one feature function for training and inference.

Idea (from the public 0.488 engine, ideas only): library evidence enters a learned ranker as
features next to the model scores, instead of the hard "hits >= 0.7 take the first slots" rule.
Training: scripts/train_trust_ranker.py on cached 026r windows (c1 and c2-sim cells). Inference:
LearnedRanker.rank with cfg ``trust_ranker`` = model directory (model.txt, features.json).

Inputs per query: the scored window (ik14, sim1, sim2, final, phys, fw) and the library pairs
(ik14, spec, cos, ent, ref_adduct) of the window structures against the query spectra.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["s1", "s2", "s0", "final", "lp", "fw", "z_s0", "z_lp", "z_fw", "z_final", "r_final",
            "lp_miss", "fw_miss", "L_cos", "L_cos_max", "L_cos_top3", "L_ent", "L_ent_max",
            "n_ref", "L_same_ad", "L_gap", "L_rank", "has_ref", "n_win", "n_spec",
            "frac_neg"]  # fmt: skip


def _z(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.sum() < 2 or np.nanstd(v) == 0:
        return np.zeros(len(v))
    return np.where(ok, (v - np.nanmean(v)) / np.nanstd(v), 0.0)


def combine(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    from casmi.candidates.learned import combine_scores

    if s2 is None or not np.isfinite(s2).any():
        return np.asarray(s1, float)
    return combine_scores(np.asarray(s1, float), np.asarray(s2, float))


def library_aggregates(pairs: pd.DataFrame, adducts: list[str]) -> pd.DataFrame:
    """pairs: ik14, spec, cos, ent, ref_adduct -> per ik14 library features (index ik14)."""
    cols = ["L_cos", "L_cos_max", "L_cos_top3", "L_ent", "L_ent_max", "n_ref", "L_same_ad"]
    if pairs is None or not len(pairs):
        return pd.DataFrame(columns=cols)
    p = pairs.copy()
    qad = {j: a for j, a in enumerate(adducts)}
    p["same"] = [qad.get(int(j)) == a for j, a in zip(p.spec, p.ref_adduct, strict=True)]
    best = p.groupby(["ik14", "spec"]).agg(cos=("cos", "max"), ent=("ent", "max"))
    g = best.groupby(level="ik14")
    f = pd.DataFrame({
        "L_cos": g.cos.mean(), "L_cos_max": g.cos.max(),
        "L_cos_top3": g.cos.apply(lambda x: np.sort(x.to_numpy())[-3:].mean()),
        "L_ent": g.ent.mean(), "L_ent_max": g.ent.max(),
    })  # fmt: skip
    f["n_ref"] = np.log1p(p.groupby("ik14").size())
    f["L_same_ad"] = p[p.same].groupby("ik14").cos.max().reindex(f.index).fillna(0.0)
    return f


def features(win: pd.DataFrame, lib: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    """win: ik14, sim1, sim2, final, phys, fw (one row per candidate); lib: library_aggregates.
    Returns the FEATURES matrix (DataFrame, same row order as win)."""
    g = pd.DataFrame(index=range(len(win)))
    g["s1"] = win.sim1.to_numpy(float)
    g["s2"] = win.sim2.to_numpy(float) if "sim2" in win else np.nan
    g["s0"] = combine(g.s1.to_numpy(), g.s2.to_numpy())
    g["final"] = win.final.to_numpy(float)
    g["lp"] = win.phys.to_numpy(float) if "phys" in win else np.nan
    g["fw"] = win.fw.to_numpy(float) if "fw" in win else np.nan
    g["lp_miss"], g["fw_miss"] = g.lp.isna().astype(float), g.fw.isna().astype(float)
    for c in ("s0", "lp", "fw", "final"):
        g[f"z_{c}"] = _z(g[c].to_numpy(float))
    g["r_final"] = g.final.rank(ascending=False).to_numpy() / len(g)
    lf = lib.reindex(win.ik14.to_numpy())
    for c in ("L_cos", "L_cos_max", "L_cos_top3", "L_ent", "L_ent_max", "n_ref", "L_same_ad"):
        g[c] = lf[c].to_numpy(float) if c in lf else np.nan
    g["has_ref"] = g.L_cos.notna().astype(float)
    best = g.L_cos.max() if g.L_cos.notna().any() else 0.0
    g["L_gap"] = g.L_cos.fillna(0.0) - best
    g["L_rank"] = g.L_cos.fillna(-1).rank(ascending=False).to_numpy() / len(g)
    g["n_win"], g["n_spec"] = np.log(max(len(g), 1)), len(modes)
    g["frac_neg"] = float(np.mean([str(m) == "negative" for m in modes])) if modes else 0.0
    return g[FEATURES]


class TrustRanker:
    def __init__(self, path: str):
        import lightgbm as lgb

        d = Path(path)
        self.booster = lgb.Booster(model_file=str(d / "model.txt"))
        meta = json.loads((d / "features.json").read_text())
        assert meta["features"] == FEATURES, "trust ranker feature list differs"

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X.to_numpy(float))

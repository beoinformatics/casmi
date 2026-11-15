"""Phase 4 ranker: baseline library hits first, then DB-window candidates by model score.

score(candidate) = mean over query spectra of cos(spec_emb, mol_emb) + prior_weight * prior
prior = w_coconut * in_coconut + w_pmid * log1p(n_pmid) + w_spectral * dep_spectral
      + w_np * dep_np + w_sid * log1p(n_sid) + w_syn * log1p(n_syn)
(defaults reproduce submissions 003/004: in_coconut + log1p(n_pmid) / 5; the dep_*/n_sid/n_syn
columns come from the DB's row-aligned cid_meta.parquet and count as 0 when absent).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi import chem
from casmi.candidates.baseline import BaselineRanker, query_mass
from casmi.models import featurize as F
from casmi.models.encoders import ContrastiveModel, EncoderConfig


@dataclass(frozen=True)
class LearnedConfig:
    ppm: float = 10.0
    tol: float = 0.01
    hit_threshold: float = 0.7
    prior_weight: float = 0.0
    w_coconut: float = 1.0
    w_pmid: float = 0.2
    w_spectral: float = 0.0
    w_np: float = 0.0
    w_sid: float = 0.0
    w_syn: float = 0.0
    max_peaks: int = 64
    n_out: int = 25

    def to_dict(self) -> dict:
        return asdict(self)


def doc_prior(win: pd.DataFrame, cfg: LearnedConfig) -> np.ndarray:
    """Documentation prior per window row (see module docstring)."""

    def col(name):
        return win[name].to_numpy(float) if name in win else np.zeros(len(win))

    return (
        cfg.w_coconut * col("in_coconut")
        + cfg.w_pmid * np.log1p(col("n_pmid"))
        + cfg.w_spectral * col("dep_spectral")
        + cfg.w_np * col("dep_np")
        + cfg.w_sid * np.log1p(col("n_sid"))
        + cfg.w_syn * np.log1p(col("n_syn"))
    )


def load_model(path: str, device: str = "cpu") -> tuple[ContrastiveModel, dict]:
    p = Path(path)
    cfg = json.loads((p / "config.json").read_text())
    model = ContrastiveModel(EncoderConfig(**cfg["encoder"]))
    model.load_state_dict(torch.load(p / "model.pt", map_location=device))
    return model.to(device).eval(), cfg


class LearnedRanker:
    def __init__(
        self,
        base: BaselineRanker,
        fp: np.ndarray,
        model: ContrastiveModel,
        cfg: LearnedConfig = LearnedConfig(),
        device: str = "cpu",
    ):
        self.base, self.fp, self.model, self.cfg = base, fp, model, cfg
        self.device = torch.device(device)

    @torch.no_grad()
    def embed_spectra(self, spectra, precursor_mz, adducts, modes, ces, instruments):
        feats = [
            F.spectrum_features(mz, it, p, a, m, c, i, F.SpectrumFeatConfig(self.cfg.max_peaks))
            for (mz, it), p, a, m, c, i in zip(
                spectra, precursor_mz, adducts, modes, ces, instruments, strict=True
            )
        ]
        t = {
            k: torch.from_numpy(np.stack([f[k] for f in feats])).to(self.device)
            for k in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz")
        }
        t = {k: (v.long() if k in ("adduct", "mode", "instrument") else v) for k, v in t.items()}
        return self.model.spec(
            t["peaks"],
            t["mask"],
            t["adduct"],
            t["mode"],
            t["instrument"],
            t["ce"],
            t["precursor_mz"],
        )

    @torch.no_grad()
    def rank(self, precursor_mz, adducts, spectra, modes, ces, instruments):
        cfg, base = self.cfg, self.base
        m = query_mass(precursor_mz, adducts)
        scores = base.lib.score_structures(spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol)
        hits = scores[scores >= cfg.hit_threshold]
        out, seen_ik, used_std = [], set(), set()

        def add(smi):
            k = chem.inchikey14(smi)
            if k and k not in seen_ik:
                seen_ik.add(k)
                out.append(smi)

        for k in hits.index:
            if len(out) >= cfg.n_out:
                break
            add(base.smiles_of[k])
            used_std.update(base.std_of.get(k, []))
        if len(out) < cfg.n_out:
            win = base.db.query(m, ppm=cfg.ppm)
            win = win[~win.ik14.isin(used_std | base.exclude_std)]
            if len(win):
                s = self.embed_spectra(spectra, precursor_mz, adducts, modes, ces, instruments)
                bits = torch.from_numpy(F.unpack(np.asarray(self.fp[win.index.to_numpy()])))
                mol = self.model.mol(bits.to(self.device))
                sim = (s @ mol.T).mean(0).cpu().numpy()
                win = win.assign(score=sim + cfg.prior_weight * doc_prior(win, cfg))
                for smi in win.sort_values("score", ascending=False, kind="stable").smiles:
                    if len(out) >= cfg.n_out:
                        break
                    add(smi)
        return out, {"mass": m, "n_hits": len(hits)}


def ce_instrument_columns(train_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Per train row: mean collision energy (eV, -1 unknown) and raw instrument string."""
    import pyarrow.parquet as pq

    t = pq.read_table(train_path, columns=["collision_energy_ev", "instrument_type"]).to_pandas()
    ce = np.array(
        [
            np.nanmean(v) if v is not None and len(v) and np.isfinite(v).any() else -1.0
            for v in t.collision_energy_ev.to_numpy()
        ],
        np.float32,
    )
    return ce, t.instrument_type.to_numpy()


__all__ = [
    "LearnedConfig",
    "LearnedRanker",
    "doc_prior",
    "load_model",
    "ce_instrument_columns",
    "pd",
]

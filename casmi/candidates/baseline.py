"""Phase 3 baseline ranker: spectral library hits, then mass-window DB candidates by prior.

Used identically by scripts/evaluate.py (validation) and casmi/pipeline.py (test).

Order of the 25 slots:
1. library structures whose score (mean over query spectra of the best same-mode cosine) is
   >= ``hit_threshold``, best first;
2. remaining DB candidates in the window, by prior: in_coconut, then n_pmid, then n_cids
   (low-scoring library structures are in the DB too and compete there on prior);
3. duplicates under the metric's InChIKey14 are dropped, so no slot is wasted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from casmi import chem
from casmi.candidates.db import CandidateDB
from casmi.candidates.library import SpectralLibrary


@dataclass(frozen=True)
class BaselineConfig:
    ppm: float = 10.0
    tol: float = 0.01
    hit_threshold: float = 0.7  # tuned on np_tune (c1/c2 blend), 2026-11-14
    max_per_struct: int = 64
    n_out: int = 25
    # DB prior. "lexi": sort by (in_coconut, n_pmid, n_cids), as in submission 001.
    # "doc": w_coconut*in_coconut + log1p(n_pmid) + w_syn*log1p(n_syn) + w_cids*log1p(n_cids)
    prior: str = "lexi"
    w_coconut: float = 2.0
    w_syn: float = 1.0
    w_cids: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def query_mass(precursor_mz, adducts) -> float:
    return float(
        np.median([chem.neutral_mass(mz, a) for mz, a in zip(precursor_mz, adducts, strict=True)])
    )


def order_by_prior(win: pd.DataFrame, cfg: BaselineConfig) -> pd.DataFrame:
    if cfg.prior == "lexi":
        return win.sort_values(["in_coconut", "n_pmid", "n_cids"], ascending=False, kind="stable")
    if cfg.prior == "doc":
        n_syn = win["n_syn"].to_numpy(float) if "n_syn" in win else 0.0
        score = (
            cfg.w_coconut * win.in_coconut.to_numpy(float)
            + np.log1p(win.n_pmid.to_numpy(float))
            + cfg.w_syn * np.log1p(n_syn)
            + cfg.w_cids * np.log1p(win.n_cids.to_numpy(float))
        )
        return win.assign(_prior=score).sort_values("_prior", ascending=False, kind="stable")
    raise ValueError(f"unknown prior {cfg.prior!r}")


class BaselineRanker:
    def __init__(
        self,
        lib: SpectralLibrary,
        db: CandidateDB,
        structures: pd.DataFrame,
        cfg: BaselineConfig = BaselineConfig(),
    ):
        """structures: ik14 (metric), smiles, std_ik14 for every library structure."""
        self.lib, self.db, self.cfg = lib, db, cfg
        self.structures = structures  # kept for rankers over a second DB (candidates.tiered)
        s = structures.drop_duplicates("ik14")
        self.smiles_of = dict(zip(s.ik14, s.smiles, strict=True))
        self.std_of = structures.groupby("ik14").std_ik14.agg(list).to_dict()
        self.exclude_std: set[str] = set()
        # validation: standard IK14s whose spectral-deposit flags must be masked (c2/c3 simulate
        # 'no public spectra', so the flags that say 'has public spectra' would leak the label)
        self.mask_spectral_std: set[str] = set()

    def rank(self, precursor_mz, adducts, spectra, modes) -> tuple[list[str], dict]:
        cfg = self.cfg
        m = query_mass(precursor_mz, adducts)
        scores = self.lib.score_structures(
            spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol, max_per_struct=cfg.max_per_struct
        )
        hits = scores[scores >= cfg.hit_threshold]
        out, seen_ik, used_std = [], set(), set()

        def add(smi: str) -> None:
            k = chem.inchikey14(smi)
            if k and k not in seen_ik:
                seen_ik.add(k)
                out.append(smi)

        for k in hits.index:
            if len(out) >= cfg.n_out:
                break
            add(self.smiles_of[k])
            used_std.update(self.std_of.get(k, []))
        if len(out) < cfg.n_out:
            win = self.db.query(m, ppm=cfg.ppm)
            if len(win):
                win = win[~win.ik14.isin(used_std | self.exclude_std)]
                win = order_by_prior(win, cfg)
                for smi in win.smiles:
                    if len(out) >= cfg.n_out:
                        break
                    add(smi)
        info = {
            "mass": m,
            "n_hits": len(hits),
            "top_score": float(scores.iloc[0]) if len(scores) else 0.0,
        }
        return out, info

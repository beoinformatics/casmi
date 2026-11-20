"""Physics-only ranker: library hits first, then the candidate window ranked by casmi.physics.

No trained model scores candidates: spectral-library matches (cosine search, as BaselineRanker)
fill the first slots, the rest of the mass window is ordered by the training-free fragment-count
score (counted bond table / fitted barriers, optional proton charge model). Two stages for
runtime: all window candidates (up to ``prescreen``) by single-cleavage fragments, the top
``rescore`` again with fragments of <= 2 cleavages; each list is ordered by its own score
(stage-2 candidates first).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi import chem
from casmi.candidates.baseline import BaselineRanker, query_mass
from casmi.physics import PhysicsScorer


@dataclass
class PhysicsConfig:
    prescreen: int = 400  # window candidates scored with depth-1 fragments (closest in mass first)
    rescore: int = 40  # top of the prescreen re-scored with depth <= 2 fragments


class PhysicsRanker:
    def __init__(self, base: BaselineRanker, scorer: PhysicsScorer, pcfg: PhysicsConfig):
        self.base, self.scorer, self.pcfg = base, scorer, pcfg
        self.n_scored = 0

    @property
    def cfg(self):
        return self.base.cfg

    @cfg.setter
    def cfg(self, value) -> None:
        self.base.cfg = value

    def rank(self, precursor_mz, adducts, spectra, modes, ces=None, instruments=None):
        b, cfg = self.base, self.base.cfg
        m = query_mass(precursor_mz, adducts)
        scores = b.lib.score_structures(
            spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol, max_per_struct=cfg.max_per_struct
        )
        hits = scores[scores >= cfg.hit_threshold]
        out, seen, used_std = [], set(), set()

        def add(smi: str) -> None:
            k = chem.inchikey14(smi)
            if k and k not in seen:
                seen.add(k)
                out.append(smi)

        for k in hits.index:
            if len(out) >= cfg.n_out:
                break
            add(b.smiles_of[k])
            used_std.update(b.std_of.get(k, []))
        n_phys = 0
        if len(out) < cfg.n_out:
            win = b.db.query(m, ppm=cfg.ppm)
            if len(win):
                win = win[~win.ik14.isin(used_std | b.exclude_std)]
            if len(win):
                ces = ces if ces is not None else [np.nan] * len(spectra)
                specs = [
                    (mz, it, float(p), 1.0 if str(a).endswith("+") else -1.0, _ev(c))
                    for (mz, it), p, a, c in zip(spectra, precursor_mz, adducts, ces, strict=True)
                ]
                # closest in mass first when the window exceeds the prescreen budget
                win = win.iloc[np.argsort(np.abs(win.mass.to_numpy() - m))[: self.pcfg.prescreen]]
                smi = win.smiles.to_numpy()
                s1 = np.array([self.scorer.score(s, specs, depth=1) for s in smi])
                s1 = np.nan_to_num(s1, nan=-1.0)
                order = np.argsort(-s1, kind="stable")
                top = order[: self.pcfg.rescore]
                s2 = np.array([self.scorer.score(smi[i], specs, depth=2) for i in top])
                s2 = np.nan_to_num(s2, nan=-1.0)
                ranked = [top[i] for i in np.argsort(-s2, kind="stable")] + list(
                    order[self.pcfg.rescore :]
                )
                n_phys = len(smi)
                for i in ranked:
                    if len(out) >= cfg.n_out:
                        break
                    add(smi[i])
        self.n_scored += n_phys
        info = {
            "mass": m,
            "n_hits": len(hits),
            "top_score": float(scores.iloc[0]) if len(scores) else 0.0,
            "n_physics": n_phys,
        }
        return out, info


def _ev(c) -> float:
    try:
        v = float(c)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) and v > 0 else np.nan

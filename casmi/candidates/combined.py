"""Ranker v2: library hits first, then DB-window candidates by analog vote + prior.

score(c) = analog_vote(c) + w_prior * prior(c)
prior(c) = in_coconut + log1p(n_pmid) / 5 + w_syn * log1p(n_syn) / 5
Candidates per window are capped at max_candidates (best by prior), so latency stays bounded on
the 90M DB.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from casmi import chem
from casmi.candidates.analog import AnalogIndex, vote
from casmi.candidates.baseline import BaselineRanker, query_mass


@dataclass(frozen=True)
class CombinedConfig:
    ppm: float = 10.0
    tol: float = 0.01
    hit_threshold: float = 0.7
    w_prior: float = 0.1
    w_syn: float = 0.5
    max_candidates: int = 5000
    power: float = 4.0
    n_out: int = 25
    # wider windows tried in turn when the +-ppm window leaves slots empty (mis-calibrated or
    # mislabelled precursors); their candidates always rank after the tight window's
    fallback_ppm: tuple[float, ...] = (50.0, 500.0)

    def to_dict(self) -> dict:
        return asdict(self)


def prior(win, w_syn: float) -> np.ndarray:
    n_syn = win["n_syn"].to_numpy(float) if "n_syn" in win else np.zeros(len(win))
    return (
        win.in_coconut.to_numpy(float)
        + np.log1p(win.n_pmid.to_numpy(float)) / 5
        + w_syn * np.log1p(n_syn) / 5
    )


class CombinedRanker:
    def __init__(
        self, base: BaselineRanker, analog: AnalogIndex, cfg: CombinedConfig = CombinedConfig()
    ):
        self.base, self.analog, self.cfg = base, analog, cfg

    def rank(self, precursor_mz, adducts, spectra, modes):
        cfg, base = self.cfg, self.base
        m = query_mass(precursor_mz, adducts)
        scores = base.lib.score_structures(spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol)
        hits = scores[scores >= cfg.hit_threshold]
        out, seen, used_std = [], set(), set()

        def add(smi):
            k = chem.inchikey14(smi)
            if k and k not in seen:
                seen.add(k)
                out.append(smi)

        for k in hits.index:
            if len(out) >= cfg.n_out:
                break
            add(base.smiles_of[k])
            used_std.update(base.std_of.get(k, []))
        an = None
        windows = [cfg.ppm, *cfg.fallback_ppm]
        for i, ppm in enumerate(windows):
            if len(out) >= cfg.n_out:
                break
            win = base.db.query(m, ppm=ppm)
            if i:  # drop what the tighter window already covered
                inner = base.db.window(m, windows[i - 1])
                win = win[(win.index < inner[0]) | (win.index >= inner[1])]
            win = win[~win.ik14.isin(used_std | base.exclude_std)]
            if not len(win):
                continue
            pr = prior(win, cfg.w_syn)
            if len(win) > cfg.max_candidates:
                keep = np.argsort(-pr, kind="stable")[: cfg.max_candidates]
                win, pr = win.iloc[keep], pr[keep]
            if an is None:
                an = self.analog.analogs(spectra, precursor_mz, modes, m)
                asmi = [base.smiles_of.get(k) for k in an.index]
                ok = [i for i, s in enumerate(asmi) if s]
                an, asmi = an.iloc[ok], [asmi[i] for i in ok]
            v = vote(win.smiles.tolist(), an, asmi, cfg.power)
            win = win.assign(score=v + cfg.w_prior * pr)
            for smi in win.sort_values("score", ascending=False, kind="stable").smiles:
                if len(out) >= cfg.n_out:
                    break
                add(smi)
        n_analogs = 0 if an is None else len(an)
        return out, {"mass": m, "n_hits": len(hits), "n_analogs": n_analogs}

"""Two-tier candidate architecture: a curated main pool plus a separately ranked big tier.

The main ranker (fusion on the ~1.1M curated DB, ``artifacts/db_cur``) fills the 25 slots as
usual. A second, cheaper ranker (the contrastive model + documentation prior on the 90M
full-PubChem DB) ranks only the structures the main pool does not have, and its best few are
placed at fixed slots (default ranks 2, 4, 6) — unless the query has a confident library hit,
in which case the main list stands unchanged.

Why (2026-11-17): mixing the 87M undocumented structures into one pool (007) lets them outrank
documented answers; the 0.48 public pipelines keep a small curated pool and give the big tier a
few gated slots. On validation the curated pool keeps ~all answers the 2.84M DB had at half the
candidates per window, and the big tier reaches answers no curated pool has (nplib c2e:
~50 % -> ~80 % external coverage).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from casmi import chem
from casmi.candidates.baseline import query_mass


@dataclass(frozen=True)
class TierConfig:
    slots: tuple[int, ...] = (2, 4, 6)  # 1-based ranks given to tier-2 structures
    gate_cos: float = 0.9  # library cosine at or above which tier 2 is not consulted


class TieredRanker:
    def __init__(self, main, tier2, tcfg: TierConfig = TierConfig()):
        """``main``: FusionRanker (or LearnedRanker) on the curated DB. ``tier2``: LearnedRanker
        on the full DB, sharing the library."""
        self.main, self.tier2, self.tcfg = main, tier2, tcfg
        self.fz = getattr(main, "fz", None)  # the pipeline's holdout masking looks for .fz/.base

    @property
    def base(self):
        return self.fz.base if self.fz is not None else self.main.base

    @property
    def cfg(self):
        return self.main.cfg

    @cfg.setter
    def cfg(self, value) -> None:  # the pipeline widens ppm through ranker.cfg
        self.main.cfg = value
        self.tier2.cfg = replace(self.tier2.cfg, ppm=value.ppm)

    def rank(self, precursor_mz, adducts, spectra, modes, ces, instruments):
        out, info = self.main.rank(precursor_mz, adducts, spectra, modes, ces, instruments)
        n_out = self.main.cfg.n_out
        t2 = self.tier2
        m = query_mass(precursor_mz, adducts)
        # tier 2 sees only what the main pool lacks: its window minus the main DB's window
        main_std = set(self.base.db.query(m, ppm=self.main.cfg.ppm).ik14)
        own = t2.base.exclude_std
        t2.base.exclude_std = own | main_std
        try:
            t_out, t_info = t2.rank(precursor_mz, adducts, spectra, modes, ces, instruments)
        finally:
            t2.base.exclude_std = own
        info = {**info, "t2_best_cos": t_info.get("best_cos", float("nan")), "t2_used": 0}
        best = t_info.get("best_cos", float("nan"))
        if best == best and best >= self.tcfg.gate_cos:
            return out, info
        seen = {chem.inchikey14(s) for s in out}
        extra = []
        for s in t_out[t_info.get("n_hits", 0) :]:  # skip tier 2's copy of the library hits
            k = chem.inchikey14(s)
            if k and k not in seen:
                seen.add(k)
                extra.append(s)
                if len(extra) >= len(self.tcfg.slots):
                    break
        merged = list(out)
        for slot, s in zip(sorted(self.tcfg.slots), extra, strict=False):
            merged.insert(min(slot - 1, len(merged)), s)
        info["t2_used"] = len(extra)
        return merged[:n_out], info


__all__ = ["TierConfig", "TieredRanker"]

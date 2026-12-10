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
    # promotion (4 Dec, the 0.514 fork's measured lever): tier 2's best structure takes rank 1 when
    # it is a strong outlier of its window and well documented: z(score) + promote_lam x pop >
    # promote_s and pop >= promote_pop (pop = log1p n_sid + log1p n_pmid). promote_s 0 = off.
    promote_s: float = 0.0
    promote_pop: float = 5.0
    promote_lam: float = 0.25
    # margin rules (6 Dec, the fork's second promotion path): rel = raw first-model score of tier
    # 2's leader minus the best raw score in the main window (both the same model, so comparable
    # across windows). rel > rel_promote: the leader takes rank 1; rel > rel_aggressive: tier 2
    # gets slots_aggressive instead of slots. None = off. Targets answers outside the main pool.
    rel_promote: float | None = None
    rel_aggressive: float | None = None
    slots_aggressive: tuple[int, ...] = (2, 4, 6, 8, 10)
    # 7 Dec (the fork puts its second engine's leader at rank 2): tier 2's leader takes slot 2 when
    # the main list has no library hit, the main leader is weak (its score gap to rank 2, in std
    # units of the window, is below rank2_weak) and tier 2's leader is an outlier of its own
    # window (z >= rank2_t2z). None = off. The remaining tier-2 structures keep the other slots.
    rank2_weak: float | None = None
    rank2_t2z: float = 0.0


class TieredRanker:
    def __init__(self, main, tier2, tcfg: TierConfig = TierConfig()):
        """``main``: FusionRanker (or LearnedRanker) on the curated DB. ``tier2``: LearnedRanker
        on the full DB, sharing the library."""
        self.main, self.tier2, self.tcfg = main, tier2, tcfg
        self.fz = getattr(main, "fz", None)  # the pipeline's holdout masking looks for .fz/.base
        if tcfg.promote_s > 0:
            tier2.export_top = True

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
        # (structures excluded from the main pool only, e.g. validation c2-out, stay in tier 2)
        main_std = set(self.base.db.query(m, ppm=self.main.cfg.ppm).ik14) - self.base.exclude_std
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
        tc = self.tcfg
        seen = {chem.inchikey14(s) for s in out}
        extra = []
        n_max = max(len(tc.slots), len(tc.slots_aggressive) if tc.rel_aggressive is not None else 0)
        for s in t_out[t_info.get("n_hits", 0) :]:  # skip tier 2's copy of the library hits
            k = chem.inchikey14(s)
            if k and k not in seen:
                seen.add(k)
                extra.append(s)
                if len(extra) >= n_max:
                    break
        rel = float("nan")
        if extra and "win_max_raw" in info:
            std = t_info.get("smi_std", {}).get(extra[0])
            raw = t_info.get("raw_of", {}).get(std)
            if raw is not None:
                rel = raw - info["win_max_raw"]
        elif extra:
            rel = float("inf")  # empty main window: tier 2 is all there is
        info["t2_rel"] = rel
        info["t2_extra"] = ";".join(extra)
        info["main_list"] = ";".join(out)
        aggressive = tc.rel_aggressive is not None and rel > tc.rel_aggressive
        slots = tc.slots_aggressive if aggressive else tc.slots
        extra_used = extra[: len(slots)]
        merged = list(out)
        rank2 = False
        if tc.rank2_weak is not None and extra and info.get("n_hits", 0) == 0:
            gz = info.get("score_gap_z", float("nan"))
            weak = gz != gz or gz < tc.rank2_weak
            rank2 = weak and float(t_info.get("db_top_z", 0.0)) >= tc.rank2_t2z
        info["t2_rank2"] = int(rank2)
        slot_list = sorted(slots)
        if rank2:
            merged.insert(min(1, len(merged)), extra_used[0])
            extra_used, slot_list = extra_used[1:], slot_list[1:]
        for slot, s in zip(slot_list, extra_used, strict=False):
            merged.insert(min(slot - 1, len(merged)), s)
        info["t2_used"] = len(extra_used) + int(rank2)
        info["t2_aggressive"] = int(aggressive)
        if tc.rel_promote is not None and extra and rel > tc.rel_promote:
            merged = [extra[0]] + [x for x in merged if x != extra[0]]
            info["t2_promoted"] = 1
        if tc.promote_s > 0 and extra and "db_top_z" in t_info:
            z, pop = t_info["db_top_z"], t_info["db_top_pop"]
            info["t2_S"], info["t2_pop"] = z + tc.promote_lam * pop, pop
            if z + tc.promote_lam * pop > tc.promote_s and pop >= tc.promote_pop:
                merged = [extra[0]] + [x for x in merged if x != extra[0]]
                info["t2_promoted"] = 1
        return merged[:n_out], info


__all__ = ["TierConfig", "TieredRanker"]

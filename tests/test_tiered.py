"""Slot logic of the two-tier ranker (casmi.candidates.tiered) with stub rankers."""

from dataclasses import dataclass, field

import pandas as pd
import pytest

from casmi.candidates import tiered
from casmi.candidates.tiered import TierConfig, TieredRanker


@dataclass(frozen=True)
class Cfg:
    ppm: float = 10.0
    n_out: int = 25


class StubDB:
    def __init__(self, ik14s):
        self.ik14s = ik14s

    def query(self, mass, ppm):
        return pd.DataFrame({"ik14": self.ik14s})


@dataclass
class StubBase:
    db: StubDB
    exclude_std: set = field(default_factory=set)


class StubRanker:
    def __init__(self, out, info, db_ik14s=()):
        self.out, self.info, self.cfg = out, info, Cfg()
        self.base = StubBase(StubDB(list(db_ik14s)))
        self.seen_exclude = None

    def rank(self, *args):
        self.seen_exclude = set(self.base.exclude_std)
        return list(self.out), dict(self.info)


@pytest.fixture(autouse=True)
def plain_keys(monkeypatch):
    monkeypatch.setattr(tiered.chem, "inchikey14", lambda s: s.upper())
    monkeypatch.setattr(tiered, "query_mass", lambda mz, add: 300.0)


def run(main_out, t2_out, t2_info, slots=(2, 4, 6), gate=0.9):
    main = StubRanker(main_out, {"n_candidates": len(main_out)}, db_ik14s=["MAINWIN"])
    t2 = StubRanker(t2_out, t2_info)
    t2.base.exclude_std = {"C3TRUTH"}
    r = TieredRanker(main, t2, TierConfig(slots=slots, gate_cos=gate))
    out, info = r.rank([300.0], ["[M+H]+"], [], [], [], [])
    return out, info, t2


def test_inserts_at_slots_and_skips_duplicates_and_hits():
    main = [f"m{i}" for i in range(25)]
    out, info, t2 = run(
        main, ["hit0", "m3", "x1", "x2", "x3", "x4"], {"best_cos": 0.5, "n_hits": 1}
    )
    assert out[:7] == ["m0", "x1", "m1", "x2", "m2", "x3", "m3"]
    assert len(out) == 25 and info["t2_used"] == 3
    # tier 2 saw the main window excluded, and its own exclusion is restored afterwards
    assert t2.seen_exclude == {"C3TRUTH", "MAINWIN"}
    assert t2.base.exclude_std == {"C3TRUTH"}


def test_confident_library_hit_keeps_main_list():
    main = [f"m{i}" for i in range(25)]
    out, info, _ = run(main, ["x1", "x2"], {"best_cos": 0.95, "n_hits": 0})
    assert out == main and info["t2_used"] == 0


def test_short_main_list_and_cfg_propagates_ppm():
    out, _, _ = run(["m0"], ["x1", "x2", "x3"], {"best_cos": float("nan"), "n_hits": 0})
    assert out == ["m0", "x1", "x2", "x3"]
    main, t2 = StubRanker([], {}), StubRanker([], {})
    r = TieredRanker(main, t2)
    r.cfg = Cfg(ppm=30.0)
    assert main.cfg.ppm == 30.0 and t2.cfg.ppm == 30.0

"""Second engine on saved windows: does the analog vote add to the model score? (plan_competitive.md
workstream 2). Input: scripts/analog_window_vote.py output (diag window + ``vote``, ``an_max_sim``).

Variants, all on the same ±10 ppm DB window per query (library slots not modelled):
  base        model score ``sim`` alone
  add w       z(sim) + w * z(vote), z within the query
  rrf         1/(60 + rank_sim) + 0.6/(60 + rank_vote)
  lead2       base order, the vote's top candidate moved to rank 2 (rank 1 locked)
  lead2@t     lead2 only when the best analog similarity an_max_sim >= t
Metrics: window MRR@25 and within-formula MRR (0-1, higher better), per split, paired change vs
base with a 95 % bootstrap interval. The pre-registered choice is add 0.5 / lead2; the rest is
reported for shape only.

    python scripts/second_engine_eval.py build/vote_Dcut_gate.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def ranks(score: np.ndarray) -> np.ndarray:
    """1-based rank of every row (stable, best first)."""
    r = np.empty(len(score), int)
    r[np.argsort(-score, kind="stable")] = np.arange(1, len(score) + 1)
    return r


def rr_of(order_score: np.ndarray, ans: np.ndarray, k: int = 25) -> float:
    if not ans.any():
        return 0.0
    r = ranks(order_score)[ans].min()
    return 1.0 / r if r <= k else 0.0


def within(score: np.ndarray, ans: np.ndarray, formula: np.ndarray) -> float:
    if not ans.any():
        return np.nan
    i = np.flatnonzero(ans)[np.argmax(score[ans])]
    same = (formula == formula[i]) & ~ans
    return 1.0 / (1 + int((score[same] > score[i]).sum()))


def variants(g: pd.DataFrame) -> dict[str, np.ndarray]:
    s = g.sim.fillna(g.sim.min()).to_numpy(float)
    v = g.vote.to_numpy(float)
    out = {"base": s}
    for w in (0.25, 0.5, 1.0):
        out[f"add {w:g}"] = z(s) + w * z(v)
    rs, rv = ranks(s), ranks(v)
    out["rrf"] = 1 / (60 + rs) + 0.6 / (60 + rv)
    amax = float(g.an_max_sim.iloc[0])
    for t in (0.0, 0.7, 0.85):
        sc = -rs.astype(float)  # base order as a score
        lead = int(np.argmax(v))
        if amax >= t and v.max() > 0 and rs[lead] > 2:
            sc = np.where(rs >= 2, sc - 1, sc)  # make room at rank 2
            sc[lead] = -2.0
        out["lead2" if t == 0 else f"lead2@{t:g}"] = sc
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--score", default="sim", help="base score column (e.g. final = full stack)")
    a = ap.parse_args()
    w = pd.read_parquet(a.path)
    w["sim"] = w[a.score]
    recs = []
    for (sp, q), g in w.groupby(["split", "qid"], sort=False):
        g = g.drop_duplicates("ik14")
        ans, f = g.is_answer.to_numpy(bool), g.formula.to_numpy()
        for name, sc in variants(g).items():
            recs.append({"split": sp, "qid": q, "variant": name, "mrr": rr_of(sc, ans),
                         "wf": within(sc, ans, f), "an_max_sim": g.an_max_sim.iloc[0]})  # fmt: skip
    r = pd.DataFrame(recs)
    rng = np.random.default_rng(0)
    print("window MRR@25 / within-formula MRR (0-1, higher better); [paired diff vs base, 95 % CI]")
    for sp, gs in r.groupby("split"):
        b = gs[gs.variant == "base"].set_index("qid")
        hi = (b.an_max_sim >= 0.7).mean()
        print(f"\n{sp} ({len(b)} queries; best analog sim >= 0.7: {hi:.0%})")
        for name, gv in gs.groupby("variant", sort=False):
            v = gv.set_index("qid").loc[b.index]
            cells = []
            for col in ("mrr", "wf"):
                d = (v[col] - b[col]).dropna().to_numpy()
                bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]
                cells.append(f"{v[col].mean():.3f} [{d.mean():+.3f}; {np.percentile(bs, 2.5):+.3f}"
                             f"..{np.percentile(bs, 97.5):+.3f}]")  # fmt: skip
            print(f"  {name:10s} mrr {cells[0]}   wf {cells[1]}")


if __name__ == "__main__":
    main()

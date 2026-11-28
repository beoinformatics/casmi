"""Same-mode vs cross-polarity analog vote on the c2 Dcut gate windows (2026-11-28).

Inputs: build/vote_Dcut_gate.parquet (same-mode vote, 26 Nov) and build/vote_Dcut_gate_cross.parquet
(scripts/analog_window_vote.py --cross --neg-only). Queries: those with a negative spectrum, present
in both. Score = z(sim) + w * z(vote), z within the query (as scripts/second_engine_eval.py).
Metrics: answer's window rank, top-1 / MRR@25 (shares 0-1, higher better); "analogs" = share of
queries with >= 1 analog, an_max_sim = mean best analog similarity.

    python scripts/cross_vote_eval.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def main() -> None:
    same = pd.read_parquet("build/vote_Dcut_gate.parquet")
    cross = pd.read_parquet("build/vote_Dcut_gate_cross.parquet")
    qs = sorted(set(cross.qid) & set(same.qid))
    rows = []
    for name, d in (("same-mode vote", same), ("cross-polarity vote", cross)):
        for _q, g in d[d.qid.isin(qs)].groupby("qid"):
            s, v, a = g.sim.to_numpy(float), g.vote.to_numpy(float), g.is_answer.to_numpy()
            if not a.any():
                continue
            for w in WEIGHTS:
                sc = z(s) + w * z(v)
                rk = 1 + int((sc[~a] >= sc[a].max()).sum())
                rows.append({"vote": name, "w": w, "split": g.split.iloc[0], "top1": rk == 1,
                             "mrr": 1 / rk if rk <= 25 else 0.0, "analogs": g.an_n.iloc[0] > 0,
                             "an_max_sim": g.an_max_sim.iloc[0]})  # fmt: skip
    r = pd.DataFrame(rows)
    print(f"{r[r.w == 0].groupby('vote').size().iloc[0]} c2 queries with a negative spectrum; "
          "shares 0-1, higher better")  # fmt: skip
    t = r.groupby(["vote", "w"])[["top1", "mrr"]].mean()
    print(t.round(3).to_string())
    print(r[r.w == 0].groupby("vote")[["analogs", "an_max_sim"]].mean().round(3).to_string())
    print(r.groupby(["split", "vote", "w"])[["top1", "mrr"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

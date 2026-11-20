"""Model-channel gate: within-formula MRR of the model score alone (EXPERIMENTS 2026-11-19).
Interim results: pass the evaluator's <path>.partial.parquet (written every 25 queries).

    python scripts/evaluate.py --predictor learned --cfg '{"model": ..., "prior_weight": 0.1,
        "db_keep": ["in_train", "in_coconut"], "diag_windows": "artifacts/cmp/X.parquet"}' \
        --splits np_holdout nplib_holdout --conditions c2 --workers 1 --max-queries-per-split 300
    python scripts/model_gate.py artifacts/cmp/model_windows.parquet artifacts/cmp/X.parquet

For each query: rank of the answer by ``sim`` among the window candidates with the answer's
formula (1 / rank), averaged per split; queries whose answer is not in the window are skipped.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def within_formula(path: str, col: str = "sim") -> dict:
    w = pd.read_parquet(path, columns=["qid", "split", "ik14", "formula", col, "is_answer"])
    w = w.rename(columns={col: "sim"})
    w["sim"] = w.sim.fillna(-np.inf)  # unscored rows (e.g. outside a reranked top) rank last
    rr: dict = {}
    for (sp, _q), g in w.groupby(["split", "qid"]):
        a = g[g.is_answer]
        if not len(a):
            continue
        s = a.sim.max()
        grp = g[g.formula == a.formula.iloc[0]]
        rr.setdefault(sp, []).append(1.0 / (1 + int((grp.sim > s).sum())))
    return {sp: (float(np.mean(v)), len(v)) for sp, v in sorted(rr.items())}


def main() -> None:
    """Arguments: parquet paths, optionally path:column (default column sim)."""
    for arg in sys.argv[1:]:
        p, _, col = arg.partition(":")
        res = within_formula(p, col or "sim")
        print(arg, "  ".join(f"{sp} {m:.3f} (n={n})" for sp, (m, n) in res.items()))


if __name__ == "__main__":
    main()

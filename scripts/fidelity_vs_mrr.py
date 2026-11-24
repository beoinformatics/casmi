"""Truth spectrum fidelity vs within-formula MRR across Learned Physics gate runs (EXPERIMENTS,
2026-11-23 evening, "Fidelity vs MRR"): per gate parquet, on the queries all of them share, the
true structure's mean log-likelihood of its observed spectrum (higher is better) and the
within-formula MRR of the Learned Physics score alone (0-1, higher is better).

    python scripts/fidelity_vs_mrr.py
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd


def main() -> None:
    ans = pd.read_parquet(
        "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
    )
    runs = {}
    for f in sorted(glob.glob("build/gate_*.parquet")):
        if "partial" in f and Path_exists(f.replace(".partial", "")):
            continue  # the finished file covers it
        if "Dcut" in f or "peakatom" in f:
            continue
        d = pd.read_parquet(f, columns=["qid", "ik14", "skipped", "curve_ll"])
        d = d[~d.skipped.astype(bool)].merge(ans, on=["qid", "ik14"])
        runs[
            f.split("gate_")[1].replace(".partial.parquet", " (partial)").replace(".parquet", "")
        ] = d
    common = set.intersection(*[set(d.qid) for d in runs.values()])
    rows = []
    for name, d in runs.items():
        d = d[d.qid.isin(common)]
        rr, ll = [], []
        for _, g in d.groupby("qid"):
            s, a = g.curve_ll.fillna(-np.inf).to_numpy(), g.is_answer.to_numpy()
            if a.any():
                rr.append(1 / (1 + (s > s[a].max()).sum()))
                ll.append(g[a].curve_ll.iloc[0])
        rows.append((name, len(rr), np.mean(rr), np.mean(ll)))
    r = pd.DataFrame(rows, columns=["gate", "n", "MRR", "truth_loglik"]).sort_values("truth_loglik")
    print(f"{len(common)} common queries")
    print(r.to_string(index=False, float_format="%.3f"))
    print(f"Spearman MRR ~ truth log-likelihood: {r.MRR.corr(r.truth_loglik, 'spearman'):.2f}")


def Path_exists(p: str) -> bool:  # noqa: N802
    from pathlib import Path

    return Path(p).exists()


if __name__ == "__main__":
    main()

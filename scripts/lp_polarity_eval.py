"""Is Learned Physics worse on negative-mode spectra? (2026-11-28)

Per query SPECTRUM of the cached 026r c1 windows (artifacts/cache/c1_026r_windows): the answer's
rank among the window candidates with the answer's formula (isomers) by that spectrum's score of
Learned Physics (phys_each; phys for single-spectrum queries) and, for reference, of the
formula-word model (fw_each / fw). Only candidates the rescore reached (top 64, finite score).
Grouped by polarity, adduct and peak count (negative spectra are sparser: confounder).

Metrics: within-formula top-1 / MRR (shares 0-1, higher better); random = mean 1 / n isomers.

    python scripts/lp_polarity_eval.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    rows = []
    for q, g in w.groupby("qid"):
        a = g[g.is_answer]
        if not len(a):
            continue
        meta = json.loads(g.spec_meta.iloc[0])
        iso = g[g.formula == a.formula.iloc[0]]
        if len(iso) < 2:
            continue
        ans = iso.is_answer.to_numpy()
        for j, mode in enumerate(meta["modes"]):
            rec = {"qid": q, "split": g.split.iloc[0], "mode": mode,
                   "adduct": meta["adducts"][j], "n_peaks": meta["n_peaks"][j]}  # fmt: skip
            for name, each, one in (("LP", "phys_each", "phys"), ("FW", "fw_each", "fw")):
                s = np.array([x[j] if isinstance(x, np.ndarray) and len(x) > j else
                              (y if len(meta["modes"]) == 1 else np.nan)
                              for x, y in zip(iso[each], iso[one], strict=True)], float)  # fmt: skip  # noqa: E501
                ok = np.isfinite(s)
                if ok.sum() < 2 or not ok[ans].any():
                    continue
                sa = s[ok & ans].max()
                rk = 1 + int((s[ok & ~ans] >= sa).sum())
                rows.append(rec | {"scorer": name, "top1": rk == 1,
                                   "mrr": 1 / rk if rk <= 25 else 0.0,
                                   "random": 1 / ok.sum(), "n_iso": int(ok.sum())})  # fmt: skip
    d = pd.DataFrame(rows)
    d["peaks"] = pd.cut(d.n_peaks, [0, 20, 50, 100, 10_000], labels=["<=20", "21-50", "51-100", ">100"])  # noqa: E501
    agg = dict(n=("top1", "size"), top1=("top1", "mean"), mrr=("mrr", "mean"),
               random=("random", "mean"), med_isomers=("n_iso", "median"))  # fmt: skip
    print("within-formula rank of the answer per spectrum; shares 0-1, higher better")
    print(d.groupby(["scorer", "mode"]).agg(**agg).round(3).to_string())
    print("\nby peak count")
    print(d.groupby(["scorer", "peaks", "mode"], observed=True).agg(**agg).round(3).to_string())
    print("\nby adduct (LP)")
    print(d[d.scorer == "LP"].groupby("adduct").agg(**agg).round(3).to_string())


if __name__ == "__main__":
    main()

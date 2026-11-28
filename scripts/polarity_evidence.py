"""How much do negative-mode query spectra help? On the score cache (artifacts/cache/c1_026r_*):
per query, the answer's rank when each component combines only positive spectra, only negative
ones, or both (user question 2026-11-27: are negative spectra weighted less, explicitly or
implicitly).

Library (c1: the answer's other spectra stay in the library), over structures with library
spectra in the window:
  both      mean over query spectra of the best same-polarity cosine (the pipeline's rule;
            a spectrum without same-polarity references drops out)
  pos, neg  the same over one polarity only
  max       best single query spectrum (no averaging)
Learned Physics / formula-word (per-spectrum log-likelihoods, rescored rows):
  both = mean over spectra (the pipeline), pos / neg = one polarity only.
Metric: share of queries with the answer at rank 1 and MRR@25 (0-1, higher better), by query
polarity mix; n = queries where the variant is defined.

    python scripts/polarity_evidence.py [--partial]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def rank_of_answer(score: pd.Series, answer: set) -> int | None:
    s = score.dropna()
    a = [k for k in s.index if k in answer]
    if not a:
        return None
    return 1 + int((s > s[a].max()).sum())


def summarize(rows: list[dict], title: str) -> None:
    d = pd.DataFrame(rows)
    if d.empty:
        print(f"\n{title}: no data")
        return
    d = d.dropna(subset=["rank"])
    d["top1"] = (d["rank"] == 1).astype(float)
    d["mrr"] = np.where(d["rank"] <= 25, 1 / d["rank"], 0.0)
    t = d.groupby(["mix", "variant"], sort=False).agg(n=("top1", "size"), top1=("top1", "mean"),
                                                     mrr=("mrr", "mean")).round(3)  # fmt: skip
    print(f"\n{title} (top-1 share / MRR@25, higher better)")
    print(t.unstack("variant").to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="artifacts/cache/c1_026r")
    ap.add_argument("--partial", action="store_true", help="read the *.partial.parquet files")
    a = ap.parse_args()
    sfx = ".partial.parquet" if a.partial else ".parquet"
    w = pd.read_parquet(a.prefix + "_windows" + sfx)
    lib = pd.read_parquet(a.prefix + "_lib" + sfx)
    answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    print(f"{w.qid.nunique()} queries in the cache so far")

    def mix_of(modes):
        neg = [m == "negative" for m in modes]
        return "all negative" if all(neg) else ("mixed" if any(neg) else "all positive")

    lib_rows, rs_rows = [], []
    for q, m in meta.items():
        modes = np.array(m["modes"])
        mix = mix_of(modes)
        ans = answers.get(q, set())
        pos_j, neg_j = np.flatnonzero(modes == "positive"), np.flatnonzero(modes == "negative")
        # library: best cosine per (structure, query spectrum)
        lq = lib[lib.qid == q]
        if len(lq):
            best = lq.groupby(["ik14", "spec"]).cos.max().unstack("spec")
            best = best.reindex(columns=range(len(modes)))
            var = {"both": best.mean(axis=1), "max": best.max(axis=1)}
            if mix == "mixed":
                var["pos"] = best[pos_j].mean(axis=1)
                var["neg"] = best[neg_j].mean(axis=1)
            for v, s in var.items():
                lib_rows.append({"mix": mix, "variant": v, "rank": rank_of_answer(s, ans)})
        # Learned Physics / formula-word per spectrum
        g = w[w.qid == q].drop_duplicates("ik14").set_index("ik14")
        for col, name in (("phys_each", "LP"), ("fw_each", "FW")):
            if col not in g:
                continue
            n_sp = len(modes)
            ok = g[col].map(lambda x, n=n_sp: x is not None and len(x) == n)
            if not ok.any():
                continue
            e = np.array(g[col][ok].tolist(), float)  # (candidates, spectra)
            idx = g.index[ok]
            var = {"both": np.nanmean(e, 1)}
            if mix == "mixed":
                var["pos"] = np.nanmean(e[:, pos_j], 1)
                var["neg"] = np.nanmean(e[:, neg_j], 1)
            for v, s in var.items():
                s = pd.Series(np.where(np.isfinite(s), s, np.nan), index=idx)
                rs_rows.append({"mix": mix, "variant": f"{name} {v}",
                                "rank": rank_of_answer(s, ans)})  # fmt: skip
    summarize(lib_rows, "library score, c1 (structures with library spectra in the window)")
    summarize(rs_rows, "rescorers over their scored rows")


if __name__ == "__main__":
    import warnings

    warnings.simplefilter("ignore", RuntimeWarning)
    main()

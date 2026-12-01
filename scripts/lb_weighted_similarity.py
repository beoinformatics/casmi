"""Library similarity measures under the LB-fitted query weights (2026-11-28).

Every cached (query spectrum, reference spectrum) pair of artifacts/cache/c1_026r_lib (same-mode
references of the window structures) scored by: greedy cosine (cached, today), weighted spectral
entropy similarity (library.entropy_similarity), and the learned matchers crosspol_v1 / v2
(embedding cosine; trained for cross-polarity pairs, applied here to same-mode pairs). Copies of
the query spectrum are dropped first (answer-structure references with cosine >= 0.99: the np-h
c1 fix; 89 % of nplib queries had one). Per structure: mean over query spectra of the best
reference (today) or max over all pairs. Answer's rank among library structures.

Weights: scripts/lb_query_weights.py (fitted to 5 LB scores on c2 window ranks; applying them to
library matching assumes the hidden test's emphasis on isomer-rich, lighter molecules carries
over). Metrics: top-1 / MRR@25 (higher better), uniform and LB-weighted, by split.

    python scripts/lb_weighted_similarity.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402
from crosspol_model_eval import Embedder  # noqa: E402
from lb_query_weights import METHODS, fit, rr_matrix  # noqa: E402

from casmi.candidates.library import SpectralLibrary, entropy_similarity  # noqa: E402

CACHE = "artifacts/cache/lb_weighted_similarity_pairs.parquet"


def pairs() -> pd.DataFrame:
    from pathlib import Path

    if Path(CACHE).exists():
        return pd.read_parquet(CACHE)
    ent_cache = Path(CACHE.replace(".parquet", ".ent.parquet"))
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    if ent_cache.exists():  # resume after the entropy step
        lc = pd.read_parquet(ent_cache)
        return embed(lc, lib)
    lc = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    ans = w[w.is_answer][["qid", "ik14"]].assign(is_answer=True)
    lc = lc.merge(ans, on=["qid", "ik14"], how="left")
    lc["is_answer"] = lc.is_answer.fillna(False).astype(bool)
    lc = lc[~(lc.is_answer & (lc.cos >= 0.99))].reset_index(drop=True)
    qr = query_rows(set(lc.qid))
    qrow = np.array([qr[q][0][j] if q in qr and j < len(qr[q][0]) else -1
                     for q, j in zip(lc.qid, lc.spec, strict=True)])  # fmt: skip
    lc["q_row"] = qrow
    lc = lc[lc.q_row >= 0].reset_index(drop=True)
    print(f"{len(lc):,} pairs after dropping copies", flush=True)
    ent = np.empty(len(lc))
    for i, (a, b) in enumerate(zip(lc.q_row, lc.lib_row, strict=True)):
        ent[i] = entropy_similarity(*lib.spectrum(int(a)), *lib.spectrum(int(b)))
        if (i + 1) % 50000 == 0:
            print(f"  entropy {i + 1:,}", flush=True)
    lc["ent"] = ent
    lc.to_parquet(ent_cache)
    return embed(lc, lib)


def embed(lc: pd.DataFrame, lib) -> pd.DataFrame:
    import gc

    rows = np.unique(np.concatenate([lc.q_row.to_numpy(), lc.lib_row.to_numpy()]))
    for name in ("crosspol_v1", "crosspol_v2"):
        emb = Embedder(lib, torch.load(f"artifacts/models/{name}/model.pt", map_location="cpu",
                                       weights_only=False))  # fmt: skip
        E = {}
        for s in range(0, len(rows), 4096):
            r = rows[s : s + 4096]
            for k, v in zip(r, emb(r), strict=True):
                E[int(k)] = v
        lc[name] = [float(E[int(a)] @ E[int(b)]) for a, b in zip(lc.q_row, lc.lib_row,
                                                                   strict=True)]  # fmt: skip
        print(f"  {name} done", flush=True)
        del emb, E
        gc.collect()
    lc.to_parquet(CACHE)
    return lc


def main() -> None:
    from pathlib import Path

    ent = Path(CACHE.replace(".parquet", ".ent.parquet"))
    lc = pd.read_parquet(ent) if "--no-learned" in sys.argv and ent.exists() else pairs()
    R, _ = rr_matrix()
    wq = pd.Series(fit(R.to_numpy(), np.array(list(METHODS.values())), 1.0, False), index=R.index)
    rows = []
    for col in [c for c in ("cos", "ent", "crosspol_v1", "crosspol_v2") if c in lc]:
        best = lc.groupby(["qid", "ik14", "spec"])[col].max()
        for agg in ("mean", "max"):
            s = best.groupby(["qid", "ik14"]).agg(agg).rename("s").reset_index()
            s = s.merge(lc[["qid", "ik14", "is_answer", "split"]].drop_duplicates(["qid", "ik14"]),
                        on=["qid", "ik14"])  # fmt: skip
            for q, g in s.groupby("qid"):
                a = g.is_answer.to_numpy()
                if not a.any():
                    continue
                x = g.s.to_numpy()
                rk = 1 + int((x[~a] >= x[a].max()).sum())
                rows.append({"measure": f"{col} ({agg})", "qid": q, "split": g.split.iloc[0],
                             "top1": rk == 1, "rr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
    r = pd.DataFrame(rows)
    r["w"] = r.qid.map(wq).fillna(0.0)
    out = {}
    for m, g in r.groupby("measure", sort=False):
        ww = g.w / g.w.sum()
        out[m] = {"n": len(g), "np MRR": g[g.split == "np_holdout"].rr.mean(),
                  "nplib MRR": g[g.split == "nplib_holdout"].rr.mean(),
                  "uniform MRR": g.rr.mean(), "uniform top-1": g.top1.mean(),
                  "LB-weighted MRR": float((ww * g.rr).sum()),
                  "LB-weighted top-1": float((ww * g.top1).sum())}  # fmt: skip
    t = pd.DataFrame(out).T.sort_values("LB-weighted MRR", ascending=False)
    print("answer's rank among library structures (c1, copies of the query removed); "
          "higher better")  # fmt: skip
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

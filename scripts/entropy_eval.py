"""Entropy similarity vs cosine on the cached library pairs (2026-11-28).

Recomputes every cached (query spectrum, reference spectrum) pair of artifacts/cache/c1_026r_lib
with library.entropy_similarity (weighted spectral entropy, Li et al. 2021; tolerance
max(0.01 Da, 20 ppm)) next to the cached greedy cosine. Per structure, two ways to combine a
query's spectra: mean over query spectra of the best reference (today) and max over all pairs.

Metrics per query polarity mix (shares 0-1):
  c1 top1 / mrr   answer's rank among structures with references (higher better)
  auc             P(answer's score > best wrong structure's score of a random query): can one
                  threshold tell true hits from false ones (higher better)
  cov@0.7cos      share of queries where the answer scores >= t, with t chosen per variant so the
                  false-hit share (best wrong structure >= t) equals cosine-mean's at 0.7 (higher
                  better); false@t is that matched false-hit share

    python scripts/entropy_eval.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402

from casmi.candidates.library import SpectralLibrary, entropy_similarity  # noqa: E402


def main() -> None:
    lib_c = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    qr = query_rows(set(lib_c.qid))
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    rows = []
    for n, (q, g) in enumerate(lib_c.groupby("qid", sort=False)):
        if q not in qr or q not in meta or not answers.get(q):
            continue
        neg = [m == "negative" for m in meta[q]["modes"]]
        mix = "all negative" if all(neg) else ("mixed" if any(neg) else "all positive")
        qs = [lib.spectrum(int(r)) for r in qr[q][0]]
        g = g[g.spec < len(qs)].copy()
        g["ent"] = [entropy_similarity(*qs[j], *lib.spectrum(int(x)))
                    for j, x in zip(g.spec.to_numpy(), g.lib_row.to_numpy(), strict=True)]  # fmt: skip
        ans = answers[q]
        for col, name in (("cos", "cosine"), ("ent", "entropy")):
            best = g.groupby(["ik14", "spec"])[col].max()
            for agg in ("mean", "max"):
                s = best.groupby("ik14").agg(agg)
                is_a = s.index.isin(list(ans))
                r = {"mix": mix, "v": f"{name} {agg}",
                     "a": float(s[is_a].max()) if is_a.any() else np.nan,
                     "wrong": float(s[~is_a].max()) if (~is_a).any() else 0.0}  # fmt: skip
                if is_a.any():
                    rk = 1 + int((s[~is_a] > r["a"]).sum())
                    r |= {"top1": rk == 1, "mrr": 1 / rk if rk <= 25 else 0.0}
                rows.append(r)
        if (n + 1) % 50 == 0:
            print(f"  {n + 1} queries", flush=True)
    d = pd.DataFrame(rows)
    ref = d[d.v == "cosine mean"]
    target_false = float((ref.wrong >= 0.7).mean())
    out = []
    for (mix, v), g in list(d.groupby(["mix", "v"], sort=False)) + [(("all", v), g) for v, g in d.groupby("v", sort=False)]:  # noqa: E501
        a, wr = g.a.dropna().to_numpy(), g.wrong.to_numpy()
        auc = float((a[:, None] > wr[None, :]).mean() + 0.5 * (a[:, None] == wr[None, :]).mean())
        dv = d[d.v == v]
        t = float(np.quantile(dv.wrong, 1 - target_false))  # same false-hit share overall
        out.append({"mix": mix, "v": v, "n": len(g), "top1": g.top1.mean(), "mrr": g.mrr.mean(),
                    "auc": auc, "t": t, "false@t": float((wr >= t).mean()),
                    "cov@t": float((g.a >= t).mean())})  # fmt: skip
    print(f"matched threshold: false-hit share {target_false:.3f} overall (cosine mean at 0.7)")
    print("c1 top1 / mrr / auc / cov@t higher better; false@t lower better")
    print(pd.DataFrame(out).set_index(["mix", "v"]).round(3).to_string())


if __name__ == "__main__":
    main()

"""Floor-peak filter on the library cosine (2026-11-28).

Floor peaks: peaks at the spectrum's lowest intensity level (within 5 %, as in
learned.spectrum_floor_share), i.e. single-ion-count peaks the timsTOF reports at its minimum.
13.7 % of negative-mode spectra have >= 30 % of their peaks at the floor (0.8 % of positive).
Filter: when a spectrum's floor share >= THR and >= MIN_LEFT peaks remain, drop its floor peaks.

Recomputes every cached (query spectrum, reference spectrum) cosine (artifacts/cache/c1_026r_lib)
under three variants: today, filter the query only, filter query and reference. Per query, the
library score is today's rule (best cosine per query spectrum, mean over query spectra).

  c1  answer's references present: answer's rank among structures with references, top-1, and
      "hit right" = best structure >= 0.7 (the pipeline's hit threshold) and it is the answer
  c2  answer's references removed (offline mask): "false hit" = some other structure >= 0.7
      (lower better: it would be placed first and push the answer down)
Grouped by query polarity mix. Metrics are shares 0-1.

    python scripts/floor_filter_eval.py [--thr 0.3]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402

from casmi.candidates.learned import spectrum_floor_share  # noqa: E402
from casmi.candidates.library import SpectralLibrary, cosine_greedy  # noqa: E402

MIN_LEFT = 3


def drop_floor(mz, it, thr: float):
    if len(it) < MIN_LEFT + 1 or spectrum_floor_share(it) < thr:
        return mz, it
    keep = ~np.isclose(it, it.min(), rtol=0.05)
    if keep.sum() < MIN_LEFT:
        return mz, it
    return mz[keep], it[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    lib_c = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    qr = query_rows(set(lib_c.qid))
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    ref_f = {}

    def ref(x, filt):
        if not filt:
            return lib.spectrum(x)
        if x not in ref_f:
            ref_f[x] = drop_floor(*lib.spectrum(x), a.thr)
        return ref_f[x]

    n_floor = [0, 0]
    rows = []
    for q, g in lib_c.groupby("qid", sort=False):
        if q not in qr or q not in meta:
            continue
        modes = meta[q]["modes"]
        neg = [m == "negative" for m in modes]
        mix = "all negative" if all(neg) else ("mixed" if any(neg) else "all positive")
        qrows, _ = qr[q]
        qs = [lib.spectrum(int(r)) for r in qrows]
        qf = [drop_floor(*s, a.thr) for s in qs]
        n_floor[0] += sum(len(f[0]) < len(s[0]) for s, f in zip(qs, qf, strict=True))
        n_floor[1] += len(qs)
        g = g[g.spec < len(qs)].copy()
        cq, cqr = [], []
        for j, x in zip(g.spec.to_numpy(), g.lib_row.to_numpy(), strict=True):
            cq.append(cosine_greedy(*qf[j], *ref(int(x), False)))
            cqr.append(cosine_greedy(*qf[j], *ref(int(x), True)))
        g["query filtered"], g["both filtered"] = cq, cqr
        g = g.rename(columns={"cos": "today"})
        ans = answers.get(q, set())
        for v in ("today", "query filtered", "both filtered"):
            s = g.groupby(["ik14", "spec"])[v].max().groupby("ik14").mean().sort_values(ascending=False)
            r = {"mix": mix, "v": v}
            in_a = [k for k in s.index if k in ans]
            if in_a:
                rk = 1 + int((s > s[in_a].max()).sum())
                r |= {"c1 top1": rk == 1, "c1 mrr": 1 / rk if rk <= 25 else 0.0,
                      "c1 hit right": bool(s.iloc[0] >= 0.7 and s.index[0] in ans)}  # fmt: skip
            s2 = s[[k not in ans for k in s.index]]
            r["c2 false hit"] = bool(len(s2) and s2.iloc[0] >= 0.7)
            rows.append(r)
    d = pd.DataFrame(rows)
    print(f"floor filter thr {a.thr}: {n_floor[0]} of {n_floor[1]} query spectra filtered; "
          f"{sum(len(v[0]) < len(lib.spectrum(k)[0]) for k, v in ref_f.items())} of {len(ref_f)} "
          "references")  # fmt: skip
    print("shares 0-1; c1 columns higher better, 'c2 false hit' lower better")
    t = d.groupby(["mix", "v"], sort=False).agg(
        n=("v", "size"), c1_top1=("c1 top1", "mean"), c1_mrr=("c1 mrr", "mean"),
        c1_hit_right=("c1 hit right", "mean"), c2_false_hit=("c2 false hit", "mean"))  # fmt: skip
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

"""Adduct-shifted library matching vs plain cosine on the cached library pairs (7 Dec).

Today's library score compares a query spectrum with same-polarity references by plain greedy
cosine, also when the reference was measured as another adduct (query [M+Na]+ vs reference
[M+H]+): fragments that keep the Na+ then never line up. Here every cached (query spectrum,
reference) pair whose adducts differ is rescored with library.multi_shift_cosine over the shifts
{0} + carrier_shifts(query adduct, reference adduct); same-adduct pairs keep their cosine.

Copies of the query spectra are dropped first (reference rows that are query rows, and answer
references with cosine >= 0.99 to a query spectrum: the np-h c1 rule), so the answer is matched
only through other measurements, as on the hidden test.

Per query, structures scored as mean over query spectra of the best reference (today's rule).
Shares 0-1: top1 / mrr = answer's rank among structures with references (higher better);
auc = P(answer score > best wrong structure's score), across queries (higher better);
false@0.7 = share of queries whose best wrong structure reaches the 0.7 hit threshold (lower
better); hit@0.7 = share whose answer reaches it (higher better).

    python scripts/shift_eval.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402

from casmi.candidates.library import (  # noqa: E402
    SpectralLibrary,
    carrier_shifts,
    multi_shift_cosine,
)


def main() -> None:
    lib_c = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    qr = query_rows(set(lib_c.qid))
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    r_add = lib.meta.adduct.to_numpy(dtype=object)
    r_prec = lib.meta.precursor_mz.to_numpy(float)
    rows, n_pairs, n_shift = [], 0, 0
    for n, (q, g) in enumerate(lib_c.groupby("qid", sort=False)):
        if q not in qr or q not in meta or not answers.get(q):
            continue
        qrow, qadd = qr[q]
        qs = [lib.spectrum(int(r)) for r in qrow]
        g = g[(g.spec < len(qs)) & ~g.lib_row.isin(set(int(x) for x in qrow))].copy()
        ans = answers[q]
        g = g[~(g.ik14.isin(list(ans)) & (g.cos >= 0.99))]
        if g.empty:
            continue
        sh = []
        for j, x, c in zip(g.spec.to_numpy(), g.lib_row.to_numpy(), g.cos.to_numpy(), strict=True):
            aq, ar = qadd[j], r_add[x]
            if aq == ar:
                sh.append(c)
                continue
            shifts = [0.0, *carrier_shifts(aq, ar, float(lib.meta.precursor_mz.iat[qrow[j]]),
                                           float(r_prec[x]))]  # fmt: skip
            sh.append(max(c, multi_shift_cosine(*qs[j], *lib.spectrum(int(x)), shifts)))
            n_shift += 1
        g["shift"] = sh
        n_pairs += len(g)
        neg = [m == "negative" for m in meta[q]["modes"]]
        mix = "all negative" if all(neg) else ("mixed" if any(neg) else "all positive")
        multi = len(set(qadd)) > 1 or any(a not in ("[M+H]+", "[M-H]-") for a in qadd)
        for col in ("cos", "shift"):
            s = g.groupby(["ik14", "spec"])[col].max().groupby("ik14").mean()
            is_a = s.index.isin(list(ans))
            r = {"mix": mix, "other_adduct": multi, "v": col,
                 "a": float(s[is_a].max()) if is_a.any() else np.nan,
                 "wrong": float(s[~is_a].max()) if (~is_a).any() else 0.0}  # fmt: skip
            if is_a.any():
                rk = 1 + int((s[~is_a] > r["a"]).sum())
                r |= {"top1": rk == 1, "mrr": 1 / rk if rk <= 25 else 0.0}
            rows.append(r)
        if (n + 1) % 50 == 0:
            print(f"  {n + 1} queries", flush=True)
    print(f"pairs {n_pairs:,}, rescored with shifts (adducts differ) {n_shift:,}")
    d = pd.DataFrame(rows)

    def summ(g):
        a, wr = g.a.dropna().to_numpy(), g.wrong.to_numpy()
        auc = float((a[:, None] > wr[None, :]).mean() + 0.5 * (a[:, None] == wr[None, :]).mean())
        return pd.Series({"n": len(g), "n_ans_ref": int(g.a.notna().sum()), "top1": g.top1.mean(),
                          "mrr": g.mrr.mean(), "auc": auc, "hit@0.7": float((g.a >= 0.7).mean()),
                          "false@0.7": float((g.wrong >= 0.7).mean())})  # fmt: skip

    print("top1 / mrr / auc / hit@0.7 higher better; false@0.7 lower better")
    print(d.groupby("v").apply(summ).round(3).to_string())
    print("\nby query adducts (other_adduct = any spectrum not [M+H]+/[M-H]-, or several adducts)")
    print(d.groupby(["other_adduct", "v"]).apply(summ).round(3).to_string())
    print("\nby polarity mix")
    print(d.groupby(["mix", "v"]).apply(summ).round(3).to_string())


if __name__ == "__main__":
    main()

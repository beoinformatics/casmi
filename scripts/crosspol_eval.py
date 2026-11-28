"""Cross-polarity library matching for negative-mode query spectra (2026-11-28).

Today score_structures compares a query spectrum only with references of the same ionisation
mode. 59 % of library structures have positive references only, so a negative spectrum of such a
structure gets no library score. Here: negative query spectra against POSITIVE references in the
mass window, scored (a) unshifted and (b) with the reference shifted by the precursor difference
(prec_query - prec_ref, ~ -2.015 Da for [M-H]- vs [M+H]+: aligns neutral losses), (c) max of both.

Simulation "answer known in positive mode only": the query's own rows and all of the answer's
negative references are removed; everything else stays (c1-like). Per structure: max over pairs.
Queries: validation queries (c1_026r cache) with >= 1 negative spectrum.

Metrics (shares 0-1): top1 / mrr = answer's rank among window structures with positive references
(higher better); has_ref = answer has a positive reference at all; ans>=t = answer scores >= t,
false>=t = best wrong structure >= t (lower better).

Distance-space variants (diff*): see diff_spectrum.

    python scripts/crosspol_eval.py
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
    cosine_greedy,
    entropy_similarity,
    multi_shift_cosine,
)


def diff_spectrum(mz, it, prec: float, k: int, with_prec: bool = True):
    """Distance space: all pairwise |m/z differences| among the top-k peaks (plus the precursor,
    weight 1, so neutral losses are included), weight sqrt(it_i * it_j). Polarity-invariant for
    fragments that keep their charge carrier (both shift by the same proton mass)."""
    o = np.argsort(-np.asarray(it))[:k]
    m, w = np.asarray(mz, float)[o], np.asarray(it, float)[o]
    if with_prec:
        m, w = np.append(m, prec), np.append(w, 1.0)
    i, j = np.triu_indices(len(m), 1)
    d, ww = np.abs(m[i] - m[j]), np.sqrt(w[i] * w[j])
    keep = d > 0.5
    d, ww = d[keep], ww[keep]
    o = np.argsort(d)
    return d[o], ww[o]


DIFFS = {"diff10": (10, True), "diff20": (20, True), "diff30": (30, True),
         "diff20_noprec": (20, False)}  # fmt: skip


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    answers = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    negq = {q for q, m in meta.items() if "negative" in m["modes"] and answers.get(q)}
    qr = query_rows(negq)
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    prec = lib.meta.precursor_mz.to_numpy()
    add = lib.meta.adduct.to_numpy(dtype=object)
    rows = []
    for n, q in enumerate(sorted(negq & set(qr))):
        qrows = qr[q][0]
        modes = lib.mode[qrows]
        mix = "all negative" if (modes == "negative").all() else "mixed"
        nq = [int(r) for r in qrows if lib.mode[r] == "negative"]
        mass = float(lib.mass_arr[qrows[0]])
        ans = answers[q]
        win = lib.window_rows(mass, 10.0)
        win = win[(lib.mode[win] == "positive") & ~np.isin(win, qrows)]
        if len(win) == 0:
            continue
        ik = lib.ik14_arr[win]
        rng = np.random.default_rng(0)
        recs = []
        dq = {(r, v): diff_spectrum(*lib.spectrum(r), prec[r], *DIFFS[v])
              for r in nq for v in DIFFS}  # fmt: skip
        dcache: dict = {}
        for k in np.unique(ik):
            rr = win[ik == k]
            if len(rr) > 32:
                rr = rng.choice(rr, 32, replace=False)
            for qrow in nq:
                qmz, qit = lib.spectrum(qrow)
                for x in rr:
                    rmz, rit = lib.spectrum(int(x))
                    sh = rmz + (prec[qrow] - prec[x])
                    for v in DIFFS:
                        if (int(x), v) not in dcache:
                            dcache[int(x), v] = diff_spectrum(rmz, rit, prec[x], *DIFFS[v])
                    dd = [cosine_greedy(*dq[qrow, v], *dcache[int(x), v], 0.02) for v in DIFFS]
                    cs = carrier_shifts(add[qrow], add[x], prec[qrow], prec[x])
                    dd += [multi_shift_cosine(qmz, qit, rmz, rit, cs),
                           multi_shift_cosine(qmz, qit, rmz, rit,
                                              [*cs, prec[qrow] - prec[x]])]  # fmt: skip
                    recs.append((k, *dd, cosine_greedy(qmz, qit, rmz, rit),
                                 cosine_greedy(qmz, qit, sh, rit),
                                 entropy_similarity(qmz, qit, rmz, rit),
                                 entropy_similarity(qmz, qit, sh, rit)))  # fmt: skip
        cols = ["ik14", *DIFFS, "carrier", "carrier_prec", "cos", "cos_sh", "ent", "ent_sh"]
        d = pd.DataFrame(recs, columns=cols)
        d["cos_both"] = d[["cos", "cos_sh"]].max(axis=1)
        d["ent_both"] = d[["ent", "ent_sh"]].max(axis=1)
        d["cos_both_diff20"] = d[["cos", "cos_sh", "diff20"]].max(axis=1)
        s_all = d.groupby("ik14").max()
        is_a = s_all.index.isin(list(ans))
        for v in s_all.columns:
            s = s_all[v]
            r = {"mix": mix, "v": v, "has_ref": bool(is_a.any()),
                 "a": float(s[is_a].max()) if is_a.any() else np.nan,
                 "wrong": float(s[~is_a].max()) if (~is_a).any() else 0.0}  # fmt: skip
            if is_a.any():
                rk = 1 + int((s[~is_a] > r["a"]).sum())
                r |= {"top1": rk == 1, "mrr": 1 / rk if rk <= 25 else 0.0, "n_struct": len(s)}
            rows.append(r)
        if (n + 1) % 20 == 0:
            print(f"  {n + 1} queries", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet("artifacts/cache/crosspol_eval.parquet")
    out = []
    for (mix, v), g in list(d.groupby(["mix", "v"], sort=False)) + [
        (("all", v), g) for v, g in d.groupby("v", sort=False)
    ]:
        h = g[g.has_ref]
        r = {"mix": mix, "v": v, "n": len(g), "has_ref": g.has_ref.mean(), "n_with_ref": len(h),
             "top1": h.top1.mean(), "mrr": h.mrr.mean(), "med_structs": h.n_struct.median()}  # fmt: skip  # noqa: E501
        for t in (0.5, 0.6, 0.7):
            r[f"ans>={t}"] = float((h.a >= t).mean())
            r[f"false>={t}"] = float((g.wrong >= t).mean())
        out.append(r)
    print("negative query spectra vs positive references; answer's negative refs removed")
    print("top1 / mrr / ans>=t higher better (among queries whose answer has positive refs); "
          "false>=t lower better")  # fmt: skip
    print(pd.DataFrame(out).set_index(["mix", "v"]).round(3).to_string())


if __name__ == "__main__":
    main()

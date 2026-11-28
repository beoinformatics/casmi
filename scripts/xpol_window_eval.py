"""Cross-polarity bonus inside the window ranking (2026-11-28), choosing its weight offline.

Scenario as in crosspol_eval.py: validation queries with >= 1 negative spectrum, query rows and the
answer's negative references removed (the answer is known in positive mode only). Today's order =
the window score `final` of the 026r stack (artifacts/cache/c1_026r_windows). New term per window
candidate: xpol = best over (negative query spectrum, positive reference of the candidate) of
max(cosine, cosine with the reference shifted by the precursor difference); 0 without positive
references. score = final + w * std(final) * xpol, w as given.

Metrics: answer's window rank, top-1 / MRR@25 (shares 0-1, higher better), plus the share of
window candidates with positive references.

    python scripts/xpol_window_eval.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402

from casmi.candidates.library import SpectralLibrary, cosine_greedy  # noqa: E402

WEIGHTS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)


def xpol_scores(lib, prec, nq, mass, cands, exclude) -> dict:
    win = lib.window_rows(mass, 10.0)
    win = win[(lib.mode[win] == "positive") & ~np.isin(win, exclude)]
    ik = lib.ik14_arr[win]
    rng = np.random.default_rng(0)
    out = {}
    for k in set(ik) & cands:
        rr = win[ik == k]
        if len(rr) > 32:
            rr = rng.choice(rr, 32, replace=False)
        best = 0.0
        for n in nq:
            qmz, qit = lib.spectrum(n)
            for x in rr:
                rmz, rit = lib.spectrum(int(x))
                best = max(best, cosine_greedy(qmz, qit, rmz, rit),
                           cosine_greedy(qmz, qit, rmz + (prec[n] - prec[x]), rit))  # fmt: skip
        out[k] = best
    return out


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    negq = {q for q, m in meta.items() if "negative" in m["modes"]}
    negq &= set(w[w.is_answer].qid)
    qr = query_rows(negq)
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    prec = lib.meta.precursor_mz.to_numpy()
    rows = []
    for n, (q, g) in enumerate(w[w.qid.isin(negq & set(qr))].groupby("qid")):
        qrows = qr[q][0]
        mix = "all negative" if (lib.mode[qrows] == "negative").all() else "mixed"
        nq = [int(r) for r in qrows if lib.mode[r] == "negative"]
        xp = xpol_scores(lib, prec, nq, float(lib.mass_arr[qrows[0]]), set(g.ik14), qrows)
        x = g.ik14.map(xp).fillna(0.0).to_numpy()
        f = g.final.to_numpy(float)
        a = g.is_answer.to_numpy()
        sd = f.std() if f.std() > 0 else 1.0
        # control (leak rule, 15 Nov): bonus for merely having positive references, scaled to the
        # mean xpol of the candidates that have them
        ind = (x > 0) * (x[x > 0].mean() if (x > 0).any() else 0.0)
        for wt, kind, xx in [(w_, "xpol", x) for w_ in WEIGHTS] + [(2.0, "has-ref control", ind)]:
            s = f + wt * sd * xx
            rk = 1 + int((s[~a] >= s[a].max()).sum())
            rows.append({"mix": mix, "w": f"{wt} {kind}", "top1": rk == 1,
                         "mrr": 1 / rk if rk <= 25 else 0.0,
                         "has_ref": float((x > 0).mean()), "ans_ref": bool((x[a] > 0).any())})  # fmt: skip  # noqa: E501
        if (n + 1) % 25 == 0:
            print(f"  {n + 1} queries", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet("artifacts/cache/xpol_window_eval.parquet")
    print("window rank of the answer, answer's negative refs removed; shares 0-1, higher better")
    for sub, name in ((d, "all queries"), (d[d.ans_ref], "answer has positive refs")):
        dd = pd.concat([sub, sub.assign(mix="all")])
        t = dd.groupby(["mix", "w"])[["top1", "mrr"]].mean()
        t["n"] = dd.groupby(["mix", "w"]).size()
        print(f"\n{name} (window share with positive refs {sub.has_ref.mean():.2f})")
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()

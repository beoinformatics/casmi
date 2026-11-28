"""Cross-polarity bonus in the window ranking, leak-free form (2026-11-28).

xpol_window_eval.py showed that a bonus for merely having positive references gets most of the
offline gain (leak rule, 15 Nov: every validation answer has public spectra). Here each score x is
measured against WRONG candidates with positive references: u = (x - median_wrong) / sd_wrong, so an
average wrong candidate with references gets 0 and no reference = 0. Scores per window candidate
(026r window, answer's negative refs and the query rows removed), max over (negative query
spectrum, positive reference) pairs:
  cos      max(cosine, cosine with the precursor shift)
  learned  embedding cosine of the cross-polarity matcher (scripts/train_crosspol.py)
  both     u_cos + u_learned
  ent      max(entropy similarity, entropy similarity with the precursor shift) (28 Nov)
score = final + w * std(final) * u. Control: has-ref indicator scaled like the old bonus.

Metrics: answer's window rank, top-1 / MRR@25 (shares 0-1, higher better).
Candidate table cached to artifacts/cache/xpol_window_cands.parquet (--reuse skips scoring).

    python scripts/xpol_window_eval2.py --model artifacts/models/crosspol_v1/model.pt
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402
from crosspol_model_eval import Embedder  # noqa: E402

from casmi.candidates.library import SpectralLibrary, cosine_greedy, entropy_similarity  # noqa: E402

CACHE = "artifacts/cache/xpol_window_cands.parquet"
WEIGHTS = (0.5, 1.0, 2.0, 3.0)


def score_candidates(model: str) -> pd.DataFrame:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    negq = {q for q, m in meta.items() if "negative" in m["modes"]} & set(w[w.is_answer].qid)
    qr = query_rows(negq)
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    emb = Embedder(lib, torch.load(model, map_location="cpu", weights_only=False))
    prec = emb.prec
    out = []
    for n, (q, g) in enumerate(w[w.qid.isin(negq & set(qr))].groupby("qid")):
        qrows = qr[q][0]
        mix = "all negative" if (lib.mode[qrows] == "negative").all() else "mixed"
        nq = [int(r) for r in qrows if lib.mode[r] == "negative"]
        win = lib.window_rows(float(lib.mass_arr[qrows[0]]), 10.0)
        win = win[(lib.mode[win] == "positive") & ~np.isin(win, qrows)]
        win = win[np.isin(lib.ik14_arr[win], g.ik14.to_numpy())]
        xc, xl, xe = {}, {}, {}
        if len(win):
            rng = np.random.default_rng(0)
            ik = lib.ik14_arr[win]
            keep = []
            for k in np.unique(ik):
                rr = win[ik == k]
                keep.append(rng.choice(rr, 32, replace=False) if len(rr) > 32 else rr)
            win = np.concatenate(keep)
            ik = lib.ik14_arr[win]
            sl = (emb(win) @ emb(nq).T).max(axis=1)
            sc = [max(max(cosine_greedy(*lib.spectrum(a), *lib.spectrum(int(x))),
                          cosine_greedy(*lib.spectrum(a), lib.spectrum(int(x))[0]
                                        + (prec[a] - prec[x]), lib.spectrum(int(x))[1]))
                      for a in nq) for x in win]  # fmt: skip
            se = [max(max(entropy_similarity(*lib.spectrum(a), *lib.spectrum(int(x))),
                          entropy_similarity(*lib.spectrum(a), lib.spectrum(int(x))[0]
                                             + (prec[a] - prec[x]), lib.spectrum(int(x))[1]))
                      for a in nq) for x in win]  # fmt: skip
            xc = pd.Series(sc).groupby(ik).max().to_dict()
            xe = pd.Series(se).groupby(ik).max().to_dict()
            xl = pd.Series(sl).groupby(ik).max().to_dict()
        out.append(g.assign(mix=mix, x_cos=g.ik14.map(xc), x_learned=g.ik14.map(xl),
                            x_ent=g.ik14.map(xe))[
            ["qid", "ik14", "mix", "final", "is_answer", "x_cos", "x_learned", "x_ent"]])  # fmt: skip  # noqa: E501
        if (n + 1) % 25 == 0:
            print(f"  {n + 1} queries", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_parquet(CACHE)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/models/crosspol_v1/model.pt")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    d = pd.read_parquet(CACHE) if a.reuse else score_candidates(a.model)
    has = d.x_cos.notna()
    wrong = has & ~d.is_answer
    u = {}
    for c in ("x_cos", "x_learned", "x_ent"):
        med, sd = d.loc[wrong, c].median(), d.loc[wrong, c].std()
        u[c] = ((d[c] - med) / sd).fillna(0.0).to_numpy()
        print(f"{c}: wrong candidates with refs median {med:.3f}, sd {sd:.3f}")
    u["both"] = u["x_cos"] + u["x_learned"]
    u["has-ref control"] = has.to_numpy(float)
    ans_ref = set(d[d.is_answer & has].qid)
    rows = []
    for q, g in d.groupby("qid"):
        ix = g.index.to_numpy()
        f, ans = g.final.to_numpy(float), g.is_answer.to_numpy()
        sd = f.std() if f.std() > 0 else 1.0
        variants = [("today", 0.0, np.zeros(len(g)))]
        variants += [(v, wt, u[v][ix]) for v in ("x_cos", "x_ent", "x_learned", "both")
                     for wt in WEIGHTS]  # fmt: skip
        variants += [("has-ref control", wt, u["has-ref control"][ix]) for wt in (0.5, 1.0)]
        for v, wt, uu in variants:
            s = f + wt * sd * uu
            rk = 1 + int((s[~ans] >= s[ans].max()).sum())
            rows.append({"qid": q, "mix": g.mix.iloc[0], "v": f"{v} w{wt}", "top1": rk == 1,
                         "mrr": 1 / rk if rk <= 25 else 0.0, "ans_ref": q in ans_ref})  # fmt: skip
    r = pd.DataFrame(rows)
    print("answer's window rank; shares 0-1, higher better")
    for sub, name in ((r, "all queries"), (r[r.ans_ref], "answer has positive refs"),
                      (r[~r.ans_ref], "answer without positive refs")):  # fmt: skip
        t = sub.groupby("v", sort=False)[["top1", "mrr"]].mean()
        t["n"] = sub.groupby("v", sort=False).size()
        print(f"\n{name}")
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()

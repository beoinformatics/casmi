"""Train the learned library-trust ranker (2026-11-29; casmi/candidates/trust.py).

Data: the 026r stack's diagnostic windows and library cache on np_tune + np_holdout +
nplib_holdout, c1 (build/run_rk_eval.sh -> artifacts/cache/rk_026r_{windows,lib}.parquet). Copies
of the query spectra are dropped from the library pairs (answer-structure pairs with cosine >=
0.99); entropy similarity is computed per pair. Each query gives two cells: c1 (as cached) and c2
(answer's library pairs removed: the answer has no public spectra, the hidden test's usual case).
User decision 29 Nov: the holdout queries are training data for this ranker.

Reports a 5-fold (grouped by query) cross-validated MRR@25 (higher better) per cell type and the
predicted LB on the cells that carry lb_stack_fit weights, then trains on everything and writes
artifacts/models/<out>/{model.txt, features.json}.

    python scripts/train_trust_ranker.py --out trust_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402
from unified_lib_eval import final_rank  # noqa: E402

from casmi.candidates.library import SpectralLibrary, entropy_similarity  # noqa: E402
from casmi.candidates.trust import FEATURES, features, library_aggregates  # noqa: E402

PARAMS = dict(objective="lambdarank", metric="None", learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, lambdarank_truncation_level=25, label_gain=[0, 1], verbose=-1,
              num_threads=4, seed=0)  # fmt: skip
ROUNDS = 300


def pairs_with_entropy(prefix: str) -> pd.DataFrame:
    cache = Path(f"artifacts/cache/{prefix}_pairs_ent.parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    lc = pd.read_parquet(f"artifacts/cache/{prefix}_lib.parquet")
    w = pd.read_parquet(f"artifacts/cache/{prefix}_windows.parquet",
                        columns=["qid", "ik14", "is_answer"])  # fmt: skip
    w = w.drop_duplicates(["qid", "ik14"])
    lc = lc.merge(w[w.is_answer][["qid", "ik14"]].assign(ans=True), on=["qid", "ik14"], how="left")
    lc["ans"] = lc.ans.fillna(False).astype(bool)
    lc = lc[~(lc.ans & (lc.cos >= 0.99))].reset_index(drop=True)
    qr = query_rows(set(lc.qid))
    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    qrow = [qr[q][0][j] if q in qr and j < len(qr[q][0]) else -1
            for q, j in zip(lc.qid, lc.spec, strict=True)]  # fmt: skip
    lc["q_row"] = qrow
    lc = lc[lc.q_row >= 0].reset_index(drop=True)
    lc["ent"] = [entropy_similarity(*lib.spectrum(int(a)), *lib.spectrum(int(b)))
                 for a, b in zip(lc.q_row, lc.lib_row, strict=True)]  # fmt: skip
    lc["ref_adduct"] = lib.meta.adduct.to_numpy()[lc.lib_row.to_numpy(int)]
    lc.to_parquet(cache)
    return lc


def cells(prefix: str) -> pd.DataFrame:
    w = pd.read_parquet(f"artifacts/cache/{prefix}_windows.parquet")
    w = w.drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))]
    pairs = pairs_with_entropy(prefix)
    out = []
    for q, g in w.groupby("qid"):
        m = json.loads(g.spec_meta.iloc[0])
        ans = set(g.ik14[g.is_answer])
        pq_ = pairs[pairs.qid == q]
        for cond in ("c1", "c2"):
            p = pq_ if cond == "c1" else pq_[~pq_.ik14.isin(ans)]
            X = features(g.reset_index(drop=True), library_aggregates(p, m["adducts"]), m["modes"])
            X["qid"], X["cond"], X["gid"] = q, cond, f"{q}|{cond}"
            X["split"], X["ik14"] = g.split.iloc[0], g.ik14.to_numpy()
            X["is_answer"] = g.is_answer.to_numpy()
            out.append(X)
    d = pd.concat(out, ignore_index=True).sort_values("gid", kind="stable")
    return d.reset_index(drop=True)


def train(d: pd.DataFrame) -> lgb.Booster:
    sizes = d.groupby("gid", sort=False).size().to_numpy()
    ds = lgb.Dataset(d[FEATURES].to_numpy(float), label=d.is_answer.astype(int).to_numpy(),
                     group=sizes)  # fmt: skip
    return lgb.train(PARAMS, ds, num_boost_round=ROUNDS)


def rr(g: pd.DataFrame, score: np.ndarray, hits_first: bool = False) -> float:
    """hits_first: library structures with L_cos >= 0.7 first by L_cos (= 026r's slot rule)."""
    L = g.L_cos.to_numpy(float) if hits_first else np.full(len(g), np.nan)
    rk = final_rank(g.ik14.to_numpy(), score, L, g.is_answer.to_numpy())
    return 1 / rk if rk <= 25 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="rk_026r")
    ap.add_argument("--out", default="trust_v1")
    a = ap.parse_args()
    d = cells(a.prefix)
    qids = np.array(sorted(d.qid.unique()))
    fold = dict(zip(qids, np.random.default_rng(0).integers(0, 5, len(qids)), strict=True))
    d["fold"] = d.qid.map(fold)
    pred = np.zeros(len(d))
    for f in range(5):
        tr = d[d.fold != f]
        te = d.fold == f
        pred[te.to_numpy()] = train(tr).predict(d.loc[te, FEATURES].to_numpy(float))
    rows = []
    for _gid, g in d.groupby("gid", sort=False):
        ix = g.index.to_numpy()
        rows.append({"qid": g.qid.iloc[0], "cond": g.cond.iloc[0], "split": g.split.iloc[0],
                     "026r": rr(g, g.final.to_numpy(), hits_first=True),
                     "window only": rr(g, g.final.to_numpy()),
                     "trust ranker": rr(g, pred[ix]),
                     "hits first + trust": rr(g, pred[ix], hits_first=True)})  # fmt: skip
    r = pd.DataFrame(rows)
    print(f"{r.qid.nunique()} queries, {len(r)} cells; 5-fold CV MRR@25 (higher better)")
    vs = ["026r", "window only", "trust ranker", "hits first + trust"]
    print(r.groupby(["split", "cond"])[vs].mean().round(3).to_string())
    wf = pd.read_csv("build/lb_stack_fit_cells.csv")[["qid", "cond", "w"]]
    rw = r.merge(wf, on=["qid", "cond"])
    if len(rw):
        p = {c: float((rw.w * rw[c]).sum() / rw.w.sum()) for c in vs}
        print(f"predicted LB on {len(rw)} weighted cells: "
              + ", ".join(f"{c} {v:.3f}" for c, v in p.items()))
    bst = train(d)
    out = Path(f"artifacts/models/{a.out}")
    out.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(out / "model.txt"))
    (out / "features.json").write_text(json.dumps({
        "features": FEATURES, "params": PARAMS, "rounds": ROUNDS, "prefix": a.prefix,
        "n_queries": int(r.qid.nunique()), "n_cells": int(len(r))}, indent=1))  # fmt: skip
    imp = pd.Series(bst.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    print("-> " + str(out) + "; top features: " +
          ", ".join(f"{k} {v:.0f}" for k, v in imp.head(10).items()))  # fmt: skip


if __name__ == "__main__":
    main()

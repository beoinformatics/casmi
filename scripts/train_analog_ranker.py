"""Train the learned analog ranker (2026-11-29; casmi/candidates/analog_rank.py).

Data: the 026r diagnostic windows (artifacts/cache/rk_026r_windows; np_tune + np_holdout +
nplib_holdout, test-like spectra, c1) and each query's analogs (build/analogs_rk_026r.parquet from
scripts/analog_window_vote.py --dump-analogs; every validation structure's spectra silenced).
Cells per query: c1 (analogs as found) and c2-far (analogs with Morgan-2 Tanimoto >= 0.7 to the
answer removed). Holdout queries are training data (user decision 29 Nov, as for the trust ranker).
Reports 5-fold (grouped by query) CV MRR@25 (higher better) for the 026r window order and the
ranker, then trains on everything -> artifacts/models/<out>/{model.txt, features.json}.

    python scripts/train_analog_ranker.py --out analog_rank_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "scripts")
from train_trust_ranker import PARAMS, ROUNDS  # noqa: E402

from casmi.candidates.analog_rank import FEATURES, features, fingerprints, tanimoto_matrix  # noqa: E402,E501


def cells() -> pd.DataFrame:
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))]
    an = pd.read_parquet("build/analogs_rk_026r.parquet")
    db = pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                       filters=[("ik14", "in", sorted(set(w.ik14)))]).to_pandas()  # fmt: skip
    smi = dict(zip(db.ik14, db.smiles, strict=True))
    out = []
    for q, g in w.groupby("qid"):
        g = g.reset_index(drop=True)
        modes = json.loads(g.spec_meta.iloc[0])["modes"]
        a = an[an.qid == q].reset_index(drop=True)
        cfp = fingerprints([smi.get(k) for k in g.ik14])
        T = tanimoto_matrix(cfp, fingerprints(a.smiles))
        ai = int(np.flatnonzero(g.is_answer)[0])
        far = T[ai] >= 0.7 if len(a) else np.zeros(0, bool)
        for cond, keep in (("c1", np.ones(len(a), bool)), ("c2-far", ~far)):
            X = features(g, a.ik14.to_numpy()[keep], a.sim.to_numpy()[keep], T[:, keep], modes)
            X["qid"], X["cond"], X["gid"], X["split"] = q, cond, f"{q}|{cond}", g.split.iloc[0]
            X["is_answer"], X["final"] = g.is_answer.to_numpy(), g.final.to_numpy(float)
            out.append(X)
    d = pd.concat(out, ignore_index=True).sort_values("gid", kind="stable")
    return d.reset_index(drop=True)


def train(d: pd.DataFrame) -> lgb.Booster:
    ds = lgb.Dataset(d[FEATURES].to_numpy(float), label=d.is_answer.astype(int).to_numpy(),
                     group=d.groupby("gid", sort=False).size().to_numpy())  # fmt: skip
    return lgb.train(PARAMS, ds, num_boost_round=ROUNDS)


def rr(score: np.ndarray, ans: np.ndarray) -> float:
    rk = int((score > score[ans].max()).sum()) + 1
    return 1 / rk if rk <= 25 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analog_rank_v1")
    a = ap.parse_args()
    d = cells()
    qids = np.array(sorted(d.qid.unique()))
    fold = dict(zip(qids, np.random.default_rng(0).integers(0, 5, len(qids)), strict=True))
    d["fold"] = d.qid.map(fold)
    pred = np.zeros(len(d))
    for f in range(5):
        te = (d.fold == f).to_numpy()
        pred[te] = train(d[~te]).predict(d.loc[te, FEATURES].to_numpy(float))
    rows = []
    for _gid, g in d.groupby("gid", sort=False):
        ans = g.is_answer.to_numpy()
        rows.append({"split": g.split.iloc[0], "cond": g.cond.iloc[0],
                     "026r window": rr(g.final.to_numpy(), ans),
                     "analog ranker": rr(pred[g.index.to_numpy()], ans)})  # fmt: skip
    r = pd.DataFrame(rows)
    print(f"{d.qid.nunique()} queries, {len(r)} cells; 5-fold CV MRR@25 (higher better)")
    vs = ["026r window", "analog ranker"]
    print(r.groupby(["split", "cond"])[vs].mean().round(3).to_string())
    bst = train(d)
    out = Path(f"artifacts/models/{a.out}")
    out.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(out / "model.txt"))
    (out / "features.json").write_text(json.dumps({
        "features": FEATURES, "params": PARAMS, "rounds": ROUNDS, "cells": ["c1", "c2-far"],
        "n_queries": int(d.qid.nunique())}, indent=1))  # fmt: skip
    imp = pd.Series(bst.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    print("-> " + str(out) + "; top features: " +
          ", ".join(f"{k} {v:.0f}" for k, v in imp.head(10).items()))  # fmt: skip


if __name__ == "__main__":
    main()

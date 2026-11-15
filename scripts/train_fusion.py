"""Train the LightGBM fusion reranker on scripts/build_fusion_data.py output.

    python scripts/train_fusion.py --data artifacts/fusion/train.parquet --out models/fusion

Objective: lambdarank over (condition, qid) groups, label 1 for the answer's rows. A random 10 %
of the query ids (all their conditions) is held out for early stopping and for a quick MRR@25
read-out; the model shipped is retrained on everything with the best iteration count.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi.fusion import FEATURES

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [1, 5, 25],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "lambdarank_truncation_level": 30,
    "verbose": -1,
    "num_threads": 4,
}


def groups_of(df: pd.DataFrame) -> np.ndarray:
    return df.groupby(["condition", "qid"], sort=False).size().to_numpy()


def mrr25(df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    d = df.assign(_s=score)
    out = {}
    for cond, g in d.groupby("condition"):
        rr = []
        for _, grp in g.groupby("qid"):
            order = np.argsort(-grp._s.to_numpy(), kind="stable")
            lab = grp.label.to_numpy()[order]
            pos = np.flatnonzero(lab)
            rr.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0)
        out[cond] = float(np.mean(rr))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/fusion/train.parquet")
    ap.add_argument("--out", default="artifacts/models/fusion")
    ap.add_argument("--features", nargs="*", default=None, help="subset of casmi.fusion.FEATURES")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    df = pd.read_parquet(args.data)
    feats = args.features or [f for f in FEATURES if f in df.columns]
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        print(f"features not in data (skipped): {missing}", flush=True)
    # keep only groups that contain the answer (lambdarank needs a relevant item)
    has = df.groupby(["condition", "qid"]).label.transform("max") > 0
    df = df[has].sort_values(["condition", "qid"], kind="stable").reset_index(drop=True)
    qids = df.qid.unique()
    rng = np.random.default_rng(args.seed)
    hold = set(rng.choice(qids, int(len(qids) * args.holdout), replace=False))
    tr, va = df[~df.qid.isin(hold)], df[df.qid.isin(hold)]
    print(
        f"{len(df)} rows, {df.groupby(['condition', 'qid']).ngroups} groups;"
        f" train {len(tr)} / holdout {len(va)} rows; {len(feats)} features",
        flush=True,
    )

    dtr = lgb.Dataset(tr[feats].to_numpy(np.float32), tr.label.to_numpy(), group=groups_of(tr))
    dva = lgb.Dataset(va[feats].to_numpy(np.float32), va.label.to_numpy(), group=groups_of(va))
    booster = lgb.train(
        PARAMS,
        dtr,
        num_boost_round=args.rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )
    best = booster.best_iteration or args.rounds
    print(f"best iteration {best}", flush=True)
    base_cols = {"model only": va.sim_mean.to_numpy(), "003 score": None}
    pw = 0.1
    base_cols["003 score"] = (
        va.sim_mean.to_numpy() + pw * (va.in_coconut.to_numpy() + va.log_n_pmid.to_numpy() / 5)
    ).copy()
    base_cols["003 score"][va.lib_cos.to_numpy() >= 0.7] += 10  # library hits first
    print("holdout MRR@25 by condition:")
    for name, sc in base_cols.items():
        print(f"  {name:12s} {mrr25(va, sc)}")
    print(f"  {'fusion':12s} {mrr25(va, booster.predict(va[feats].to_numpy(np.float32)))}")

    imp = pd.Series(booster.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("gain importance:\n" + (imp / imp.sum()).round(3).to_string())

    dall = lgb.Dataset(df[feats].to_numpy(np.float32), df.label.to_numpy(), group=groups_of(df))
    final = lgb.train(PARAMS, dall, num_boost_round=best)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final.save_model(str(out / "model.txt"))
    (out / "fusion.json").write_text(
        json.dumps(
            {
                "features": feats,
                "params": PARAMS,
                "best_iteration": best,
                "data": args.data,
                "n_rows": len(df),
                "holdout_mrr": mrr25(va, booster.predict(va[feats].to_numpy(np.float32))),
                "importance_gain": (imp / imp.sum()).round(4).to_dict(),
            },
            indent=1,
        )
    )
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

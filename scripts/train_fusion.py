"""Train the LightGBM fusion reranker on scripts/build_fusion_data.py output.

    python scripts/train_fusion.py --data artifacts/fusion/train.parquet --out models/fusion \
        --documented-only --folds 5

Objective: lambdarank over (condition, qid) groups, label 1 for the answer's rows. Either a
random 10 % of the query ids (all their conditions) is held out for early stopping and a quick
MRR@25 read-out, or (--folds K) a query-level K-fold gives out-of-fold scores for every query and
the mean best iteration; the model shipped is retrained on everything with that iteration count.

--documented-only drops queries whose answer has neither a PubChem literature reference nor a
COCONUT entry. Validation answers are always train structures, and the 2.84M DB holds train-only
structures next to literature/COCONUT ones, so "undocumented" identifies the answer (97.6 % of the
e180 answers; 22 % of their window decoys). Hidden-test class-2 answers are documented by
definition, so a model trained with that signal promotes train-only decoys over the truth.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi.fusion import FEATURES, with_prior

PRIOR_GRID = (0.1, 0.3, 0.6)

DOC_FEATURES = (
    "in_coconut",
    "log_n_pmid",
    "log_n_cids",
    "coconut_np",
    "dep_spectral",
    "dep_np",
    "log_n_sid",
    "log_n_syn",
)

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
        out[cond] = round(float(np.mean(rr)), 4)
    return out


def fit(params: dict, tr: pd.DataFrame, va: pd.DataFrame, feats: list[str], rounds: int):
    dtr = lgb.Dataset(
        tr[feats].to_numpy(np.float32), tr.label.to_numpy(), group=groups_of(tr), weight=tr.w
    )
    dva = lgb.Dataset(va[feats].to_numpy(np.float32), va.label.to_numpy(), group=groups_of(va))
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return booster, booster.best_iteration or rounds


def reference_scores(va: pd.DataFrame) -> dict[str, np.ndarray]:
    """Scores the fusion is compared with: the contrastive model alone and submission 003's rule."""
    pw = 0.1
    s003 = va.sim_mean.to_numpy() + pw * (va.in_coconut.to_numpy() + va.log_n_pmid.to_numpy() / 5)
    s003 = s003.copy()
    s003[va.lib_cos.to_numpy() >= 0.7] += 10  # library hits first
    return {"model only": va.sim_mean.to_numpy(), "003 score": s003}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", nargs="+", default=["artifacts/fusion/train.parquet"], help="feature parquet(s)"
    )
    ap.add_argument("--out", default="artifacts/models/fusion")
    ap.add_argument("--features", nargs="*", default=None, help="subset of casmi.fusion.FEATURES")
    ap.add_argument(
        "--no-doc",
        action="store_true",
        help="drop the documentation features (in_coconut, n_pmid, n_cids, coconut_np, dep_*, "
        "n_sid, n_syn): a spectral-only fusion; add the prior at ranking time instead",
    )
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=0, help="query-level K-fold (0 = one holdout)")
    ap.add_argument("--leaves", type=int, default=PARAMS["num_leaves"])
    ap.add_argument("--min-leaf", type=int, default=PARAMS["min_data_in_leaf"])
    ap.add_argument(
        "--documented-only",
        action="store_true",
        help="drop queries whose answer has no PubChem literature / COCONUT entry (see docstring)",
    )
    ap.add_argument(
        "--monotone-doc",
        action="store_true",
        help="documentation features may only increase the score (LightGBM monotone constraints):"
        " blocks the 'undocumented = answer' direction while keeping all queries for training",
    )
    ap.add_argument(
        "--balance-splits",
        action="store_true",
        help="row weight 1 / (queries in the row's split): np_tune counts as much as e180",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    params = {**PARAMS, "num_leaves": args.leaves, "min_data_in_leaf": args.min_leaf}

    df = pd.concat([pd.read_parquet(p) for p in args.data], ignore_index=True)
    if len(args.data) > 1:
        print(f"{len(df)} rows from {len(args.data)} files", flush=True)
    feats = args.features or [f for f in FEATURES if f in df.columns]
    if args.no_doc:
        feats = [f for f in feats if f not in DOC_FEATURES]
    if args.monotone_doc:
        mono = {"in_coconut", "log_n_pmid", "log_n_cids", "dep_np", "log_n_sid", "log_n_syn"}
        mono |= {"lib_cos", "lib_hit"}  # a better library match may never lower the score
        params["monotone_constraints"] = [1 if f in mono else 0 for f in feats]
        params["monotone_constraints_method"] = "advanced"
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        print(f"features not in data (skipped): {missing}", flush=True)
    # keep only groups that contain the answer (lambdarank needs a relevant item)
    has = df.groupby(["condition", "qid"]).label.transform("max") > 0
    df = df[has].sort_values(["condition", "qid"], kind="stable").reset_index(drop=True)
    n_all = df.qid.nunique()
    if args.documented_only:
        pos = df[df.label == 1]
        doc_q = set(pos.qid[(pos.log_n_pmid > 0) | (pos.in_coconut > 0)])
        df = df[df.qid.isin(doc_q)].reset_index(drop=True)
        by_split = df.drop_duplicates("qid").groupby("split").size().to_dict()
        print(f"documented-only: {len(doc_q)}/{n_all} queries kept {by_split}", flush=True)
    df["w"] = 1.0
    if args.balance_splits and "split" in df:
        nq = df.drop_duplicates("qid").groupby("split").size()
        df["w"] = (nq.max() / df.split.map(nq)).to_numpy(float)
        print(f"split weights: {(nq.max() / nq).round(2).to_dict()}", flush=True)
    qids = df.qid.unique()
    rng = np.random.default_rng(args.seed)
    print(
        f"{len(df)} rows, {df.groupby(['condition', 'qid']).ngroups} groups, {len(qids)} queries;"
        f" {len(feats)} features; leaves {args.leaves}, min_leaf {args.min_leaf}",
        flush=True,
    )

    if args.folds > 1:
        fold = pd.Series(rng.permutation(len(qids)) % args.folds, index=qids)
        oof = np.zeros(len(df))
        bests, imps = [], []
        for k in range(args.folds):
            hold = set(fold.index[fold == k])
            m = df.qid.isin(hold).to_numpy()
            booster, best = fit(params, df[~m], df[m], feats, args.rounds)
            oof[m] = booster.predict(df[m][feats].to_numpy(np.float32))
            bests.append(best)
            imps.append(pd.Series(booster.feature_importance("gain"), index=feats))
            print(f"fold {k}: best iteration {best}, holdout {mrr25(df[m], oof[m])}", flush=True)
        best = int(np.mean(bests))
        va, va_score = df, oof
        imp = sum(imps)
        print(f"out-of-fold MRR@25 by condition ({args.folds} folds, mean best {best}):")
    else:
        hold = set(rng.choice(qids, int(len(qids) * args.holdout), replace=False))
        tr, va = df[~df.qid.isin(hold)], df[df.qid.isin(hold)]
        print(f"train {len(tr)} / holdout {len(va)} rows", flush=True)
        booster, best = fit(params, tr, va, feats, args.rounds)
        va_score = booster.predict(va[feats].to_numpy(np.float32))
        imp = pd.Series(booster.feature_importance("gain"), index=feats)
        print(f"best iteration {best}\nholdout MRR@25 by condition:")
    for name, sc in reference_scores(va).items():
        print(f"  {name:12s} {mrr25(va, sc)}")
    fusion_mrr = mrr25(va, va_score)
    print(f"  {'fusion':12s} {fusion_mrr}")
    # fusion score standardised per query + w * documentation prior (casmi.fusion.with_prior)
    prior_mrr = {}
    for w in PRIOR_GRID:
        sc = np.zeros(len(va))
        for _, idx in va.groupby(["condition", "qid"], sort=False).indices.items():
            sc[idx] = with_prior(va_score[idx], va.iloc[idx], w)
        prior_mrr[w] = mrr25(va, sc)
        print(f"  {'fusion+' + str(w) + 'prior':12s} {prior_mrr[w]}")
        if "split" in va:
            for s_, g in va.groupby("split"):
                print(f"    {s_:14s} {mrr25(g, sc[g.index.to_numpy()])}")
    if "split" in va:
        for s, g in va.groupby("split"):
            print(f"    {s:14s} 003 {mrr25(g, reference_scores(g)['003 score'])}")
            print(f"    {s:14s} fusion {mrr25(g, va_score[g.index.to_numpy()])}")

    imp = (imp / imp.sum()).sort_values(ascending=False)
    print("gain importance:\n" + imp.round(3).to_string())

    dall = lgb.Dataset(
        df[feats].to_numpy(np.float32), df.label.to_numpy(), group=groups_of(df), weight=df.w
    )
    final = lgb.train(params, dall, num_boost_round=best)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final.save_model(str(out / "model.txt"))
    (out / "fusion.json").write_text(
        json.dumps(
            {
                "features": feats,
                "params": params,
                "best_iteration": best,
                "folds": args.folds,
                "documented_only": args.documented_only,
                "no_doc": args.no_doc,
                "monotone_doc": args.monotone_doc,
                "balance_splits": args.balance_splits,
                "data": list(args.data),
                "n_rows": len(df),
                "n_queries": int(len(qids)),
                "holdout_mrr": fusion_mrr,
                "holdout_mrr_with_prior": {str(k): v for k, v in prior_mrr.items()},
                "importance_gain": imp.round(4).to_dict(),
            },
            indent=1,
        )
    )
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

"""Prototype: learned library-trust ranker on cached features (2026-11-29, diagnostic).

Idea from the public 0.488 engine (ideas only): library evidence as features of a learned ranker
trained across class regimes, instead of the hard ">= 0.7 takes a slot" rule. Our features, our
caches; nothing is rerun.
Rows: candidates of the cached 026r c1 windows (319 holdout queries), each query twice:
  c1  answer's library features as cached (copies of the query spectra removed)
  c2  answer's library features set to "no references" (c2-sim)
Features per candidate: Dcut / Dphys / combined score, Learned Physics (w256 and hybrid delta) and
formula-word (raw, within-query z and rank, missing flags), library cosine and entropy (mean of
best per spectrum, max, top-3, number of references, same-adduct max, gap to the best, rank),
cross-polarity match (negative queries), window size, number of spectra, negative share. No
documentation prior.
Training: LightGBM lambdarank, 5 folds grouped by query (both cells of a query in the same fold):
every query is scored by a model that never saw it. These are np_holdout / nplib_holdout queries:
a diagnostic of the approach, not a shippable model (that one trains on np_tune).
Lists: (a) ranker order; (b) hits >= 0.7 first, then ranker order.
Metric: MRR@25 per cell (higher better); predicted LB = weighted with build/lb_stack_fit_cells.csv.

    python scripts/ranker_proto.py
"""

from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from lp_refmix_eval import zt  # noqa: E402
from unified_lib_eval import final_rank  # noqa: E402

from casmi.candidates.learned import combine_scores  # noqa: E402

NUM = ["s1", "s2", "s0", "final", "lp", "lp_h", "fw", "z_s0", "z_lp", "z_lph", "z_fw", "z_final",
       "r_final", "lp_miss", "fw_miss",
       "L_cos", "L_cos_max", "L_cos_top3", "L_ent", "L_ent_max", "n_ref", "L_same_ad", "L_gap",
       "L_rank", "has_ref", "x_cos", "n_win", "n_spec", "frac_neg"]  # fmt: skip


def lib_features() -> pd.DataFrame:
    p = pd.read_parquet("artifacts/cache/lb_weighted_similarity_pairs.ent.parquet")
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    qad = {(q, j): a for q, m in meta.items() for j, a in enumerate(m["adducts"])}
    p["same_ad"] = [qad.get((q, j)) == a for q, j, a in zip(p.qid, p.spec, p.adduct, strict=True)]
    best = p.groupby(["qid", "ik14", "spec"]).agg(cos=("cos", "max"), ent=("ent", "max"))
    g = best.groupby(["qid", "ik14"])
    f = pd.DataFrame({
        "L_cos": g.cos.mean(), "L_cos_max": g.cos.max(),
        "L_cos_top3": g.cos.apply(lambda x: np.sort(x.to_numpy())[-3:].mean()),
        "L_ent": g.ent.mean(), "L_ent_max": g.ent.max(),
    })  # fmt: skip
    f["n_ref"] = np.log1p(p.groupby(["qid", "ik14"]).size())
    sa = p[p.same_ad].groupby(["qid", "ik14"]).cos.max()
    f["L_same_ad"] = sa.reindex(f.index).fillna(0.0)
    return f.reset_index()


def build() -> pd.DataFrame:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))]
    w = w.merge(lib_features(), on=["qid", "ik14"], how="left")
    x = pd.read_parquet("artifacts/cache/xpol_window_cands.parquet")[["qid", "ik14", "x_cos"]]
    w = w.merge(x, on=["qid", "ik14"], how="left")
    h = pd.read_parquet("build/gate_hybrid_w256_v4.parquet", columns=["qid", "ik14", "curve_ll"])
    b = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "curve_ll"])
    d = h.merge(b, on=["qid", "ik14"], suffixes=("_h", "_b"))
    d["dlp"] = d.curve_ll_h - d.curve_ll_b
    w = w.merge(d[["qid", "ik14", "dlp"]], on=["qid", "ik14"], how="left")
    out = []
    libcols = ["L_cos", "L_cos_max", "L_cos_top3", "L_ent", "L_ent_max", "n_ref", "L_same_ad"]
    for q, g in w.groupby("qid"):
        g = g.copy()
        m = json.loads(g.spec_meta.iloc[0])
        g["s1"], g["s2"] = g.sim1.astype(float), g.sim2.astype(float)
        g["s0"] = combine_scores(g.s1.to_numpy(), g.s2.to_numpy())
        g["lp"] = g.phys.astype(float)
        g["lp_h"] = g.lp + g.dlp.fillna(0.0)
        g["fw"] = g.fw.astype(float)
        g["lp_miss"], g["fw_miss"] = g.lp.isna().astype(float), g.fw.isna().astype(float)
        for c, z in (("s0", "z_s0"), ("lp", "z_lp"), ("lp_h", "z_lph"), ("fw", "z_fw"),
                     ("final", "z_final")):  # fmt: skip
            g[z] = zt(g[c].to_numpy(float))
        g["r_final"] = g.final.rank(ascending=False) / len(g)
        g["n_win"], g["n_spec"] = np.log(len(g)), len(m["modes"])
        g["frac_neg"] = np.mean([x == "negative" for x in m["modes"]])
        for cond in ("c1", "c2"):
            c = g.copy()
            if cond == "c2":
                c.loc[c.is_answer, libcols + ["x_cos"]] = np.nan
            c["has_ref"] = c.L_cos.notna().astype(float)
            best = c.L_cos.max() if c.L_cos.notna().any() else 0.0
            c["L_gap"] = c.L_cos.fillna(0.0) - best
            c["L_rank"] = c.L_cos.fillna(-1).rank(ascending=False) / len(c)
            c["cond"], c["gid"] = cond, f"{q}|{cond}"
            out.append(c)
    return pd.concat(out, ignore_index=True)


def rr_lists(c: pd.DataFrame, score: np.ndarray) -> tuple[float, float, float]:
    ans = c.is_answer.to_numpy()
    ik = c.ik14.to_numpy()
    L = c.L_cos.to_numpy(float)
    r = []
    for sc, Lx in ((score, np.full(len(c), np.nan)), (score, L), (c.final.to_numpy(float), L)):
        rk = final_rank(ik, sc, Lx, ans)
        r.append(1 / rk if rk <= 25 else 0.0)
    return tuple(r)


def main() -> None:
    global NUM
    if "--no-library" in sys.argv:
        NUM = [c for c in NUM if not c.startswith(("L_", "n_ref", "has_ref", "x_cos"))]
    if "--no-refcount" in sys.argv:
        NUM = [c for c in NUM if c not in ("n_ref", "has_ref")]
    print("features:", len(NUM))
    d = build()
    d = d.sort_values(["gid"]).reset_index(drop=True)
    qids = np.array(sorted(d.qid.unique()))
    fold_of = dict(zip(qids, np.random.default_rng(0).integers(0, 5, len(qids)), strict=True))
    d["fold"] = d.qid.map(fold_of)
    wf = pd.read_csv("build/lb_stack_fit_cells.csv")[["qid", "cond", "w"]]
    d = d.merge(wf, on=["qid", "cond"], how="left").fillna({"w": 0.0})
    d = d.sort_values(["gid"]).reset_index(drop=True)
    params = dict(objective="lambdarank", metric="None", learning_rate=0.05, num_leaves=15,
                  min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, lambdarank_truncation_level=25, label_gain=[0, 1], verbose=-1,
                  num_threads=4)  # fmt: skip
    res = {}
    for tag, use_w in (("unweighted", False), ("LB-weighted training", True)):
        pred = np.zeros(len(d))
        for f in range(5):
            tr, te = d[d.fold != f], d[d.fold == f]
            sizes = tr.groupby("gid", sort=False).size().to_numpy()
            gw = tr.w.to_numpy() * len(tr) / max(tr.w.sum(), 1e-9) if use_w else None
            ds = lgb.Dataset(tr[NUM].to_numpy(float), label=tr.is_answer.astype(int).to_numpy(),
                             group=sizes, weight=gw)  # fmt: skip
            bst = lgb.train(params, ds, num_boost_round=300)
            pred[te.index] = bst.predict(te[NUM].to_numpy(float))
        res[tag] = pred
        if tag == "unweighted":
            imp = pd.Series(bst.feature_importance("gain"), index=NUM).sort_values(ascending=False)
            print("feature importance (gain, last fold):",
                  ", ".join(f"{k} {v:.0f}" for k, v in imp.head(12).items()))  # fmt: skip
    rows = []
    for gid, c in d.groupby("gid", sort=False):
        ix = c.index.to_numpy()
        base = rr_lists(c, c.final.to_numpy(float))[2]
        r = {"gid": gid, "cond": c.cond.iloc[0], "split": c.split.iloc[0], "w": c.w.iloc[0],
             "026r (rebuilt)": base}  # fmt: skip
        for tag, pred in res.items():
            a, b_, _ = rr_lists(c, pred[ix])
            r[f"ranker, {tag}"] = a
            r[f"hits first + ranker, {tag}"] = b_
        rows.append(r)
    r = pd.DataFrame(rows)
    vs = [c for c in r.columns if c not in ("gid", "cond", "split", "w")]
    t = pd.DataFrame({
        "c1": r[r.cond == "c1"][vs].mean(), "c2-sim": r[r.cond == "c2"][vs].mean(),
        "np": r[r.split == "np_holdout"][vs].mean(),
        "nplib": r[r.split == "nplib_holdout"][vs].mean(),
        "predicted LB": (r[vs].multiply(r.w, axis=0)).sum() / r.w.sum(),
    })  # fmt: skip
    t["vs 026r"] = t["predicted LB"] - t.loc["026r (rebuilt)", "predicted LB"]
    print(f"{r.gid.nunique()} cells; MRR@25 (higher better); predicted LB via lb_stack_fit weights")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

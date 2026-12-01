"""Model-term router check (2026-11-29, diagnostic): does a learned ranker over our model terms,
with and without analog features, beat 026r's fixed combination?

Data: the 026r diagnostic windows (artifacts/cache/rk_026r_*, c1, np_tune + np_holdout +
nplib_holdout) via train_trust_ranker.cells (each query twice: c1 and c2-sim = answer's library
pairs removed) plus the analog vote of build/vote_rk_026r.parquet (scripts/analog_window_vote.py;
every spectrum of every validation structure is silenced, so the answer never votes for itself).
Feature sets (no library-hit features in any of them; the library only enters via hits-first):
  terms    Dcut / Dphys / combined, Learned Physics, formula-word, prior, final; within-query z and
           rank; term agreement (spread of the per-term ranks); window / query context
  +analog  terms + vote, Tanimoto to the best analog, max Tanimoto, best analog similarity,
           number of analogs, within-query z of the vote
Training: LightGBM lambdarank, 5 folds grouped by query (both cells in the same fold).
Metric: MRR@25 per cell (higher better), list as 026r (hits >= 0.7 first) or window only;
predicted LB = cells weighted with build/lb_stack_fit_cells.csv.

    python scripts/router_cv.py
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from train_trust_ranker import PARAMS, ROUNDS, cells, rr  # noqa: E402

from casmi.candidates.trust import _z  # noqa: E402

TERMS = ["s1", "s2", "s0", "final", "lp", "fw", "prior", "z_s0", "z_lp", "z_fw", "z_final",
         "z_prior", "r_final", "r_s1", "r_s2", "r_lp", "r_fw", "r_prior", "rank_spread",
         "lp_miss", "fw_miss", "n_win", "n_spec", "frac_neg"]  # fmt: skip
ANALOG = ["vote", "an_top1", "an_tmax", "an_max_sim", "an_n", "z_vote"]


def add_features(d: pd.DataFrame, w: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(w[["qid", "ik14", "prior"]], on=["qid", "ik14"], how="left")
    d = d.merge(v[["qid", "ik14", *ANALOG[:-1]]], on=["qid", "ik14"], how="left")
    out = []
    for _, g in d.groupby("gid", sort=False):
        g = g.copy()
        g["z_prior"] = _z(g.prior.to_numpy(float))
        g["z_vote"] = _z(g.vote.to_numpy(float))
        for c, r in (("s1", "r_s1"), ("s2", "r_s2"), ("lp", "r_lp"), ("fw", "r_fw"),
                     ("prior", "r_prior")):  # fmt: skip
            g[r] = g[c].rank(ascending=False).to_numpy() / len(g)
        g["rank_spread"] = g[["r_s1", "r_s2", "r_lp", "r_fw"]].std(axis=1)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def cv(d: pd.DataFrame, feats: list[str]) -> np.ndarray:
    pred = np.zeros(len(d))
    for f in range(5):
        tr = d[d.fold != f]
        te = (d.fold == f).to_numpy()
        sizes = tr.groupby("gid", sort=False).size().to_numpy()
        ds = lgb.Dataset(tr[feats].to_numpy(float), label=tr.is_answer.astype(int).to_numpy(),
                         group=sizes)  # fmt: skip
        bst = lgb.train(PARAMS, ds, num_boost_round=ROUNDS)
        pred[te] = bst.predict(d.loc[te, feats].to_numpy(float))
    return pred


def main() -> None:
    global TERMS
    if "--no-prior" in sys.argv:  # the documentation prior is inflated on np (026a: LB-neutral)
        TERMS = [c for c in TERMS if "prior" not in c]
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    v = pd.read_parquet("build/vote_rk_026r.parquet").drop_duplicates(["qid", "ik14"])
    d = add_features(cells("rk_026r"), w, v)
    d = d.sort_values("gid", kind="stable").reset_index(drop=True)
    qids = np.array(sorted(d.qid.unique()))
    fold = dict(zip(qids, np.random.default_rng(0).integers(0, 5, len(qids)), strict=True))
    d["fold"] = d.qid.map(fold)
    preds = {"terms": cv(d, TERMS), "+analog": cv(d, TERMS + ANALOG)}
    rows = []
    for _gid, g in d.groupby("gid", sort=False):
        ix = g.index.to_numpy()
        r = {"qid": g.qid.iloc[0], "cond": g.cond.iloc[0], "split": g.split.iloc[0],
             "026r": rr(g, g.final.to_numpy(), hits_first=True),
             "026r window only": rr(g, g.final.to_numpy())}  # fmt: skip
        for k, p in preds.items():
            r[f"router {k}, window only"] = rr(g, p[ix])
            r[f"router {k}, hits first"] = rr(g, p[ix], hits_first=True)
        rows.append(r)
    r = pd.DataFrame(rows)
    vs = [c for c in r.columns if c not in ("qid", "cond", "split")]
    wf = pd.read_csv("build/lb_stack_fit_cells.csv")[["qid", "cond", "w"]]
    rw = r.merge(wf, on=["qid", "cond"])
    t = r.groupby(["split", "cond"])[vs].mean().T
    t[("predicted LB", "")] = [(rw.w * rw[c]).sum() / rw.w.sum() for c in vs]
    t[("vs 026r", "")] = t[("predicted LB", "")] - t.loc["026r", ("predicted LB", "")]
    print(f"{r.qid.nunique()} queries, {len(r)} cells ({len(rw)} with LB weights); 5-fold CV "
          "MRR@25 (higher better)")  # fmt: skip
    print(t.round(3).to_string())
    r.to_csv("build/router_cv_cells" + ("_noprior" if "--no-prior" in sys.argv else "") + ".csv",
             index=False)


if __name__ == "__main__":
    main()

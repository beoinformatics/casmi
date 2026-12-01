"""Hits rule and analog gate variants on cached 026r windows (2026-11-29, diagnostic).

Data: artifacts/cache/rk_026r_windows (026r scores, top 64, c1, 509 queries), its library pairs
with copies of the query spectra removed (rk_026r_pairs_ent), and each query's analogs
(build/analogs_rk_026r.parquet; every validation structure's spectra silenced).
Conditions per query:
  c1      library pairs as cached
  c2      the answer's library pairs removed
  c2-far  pairs and analogs of every structure with Morgan-2 Tanimoto >= 0.7 to the answer removed
Lists start from 026r's final score.
A. hits rules (hit = mean over spectra of the best cosine >= 0.7, as 026r):
  R0 026r: all hits first by cosine           W  window only (no hits rule)
  R1 hits the model ranks <= 3 first; other hits from slot 2 (after the window leader)
  R2 hits with cosine >= 0.8 and > 10 matching references first; other hits from slot 2
  R3 slot 1 only for hits meeting R1 and R2; other hits from slot 2
B. analog gate: score = z(final) + w * z(feature) when the best analog similarity >= tau;
   features mean (sim^4-weighted mean Tanimoto, = 026w), wmax_p (max Tanimoto * sim^p, p 1/3/6),
   top1 (Tanimoto to the best analog); w and tau tuned on np_tune (mean of c2 and c2-far),
   reported on the holdouts.
C. learned: LightGBM lambdarank on model terms (no prior) + analog features, 5-fold CV by query.
Metric: MRR@25 (higher better); mixes = s * c1 + (1 - s) * c2-far for class-1 share s.

    python scripts/hits_analog_eval.py
"""

from __future__ import annotations

import itertools
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, "scripts")
from train_trust_ranker import PARAMS, ROUNDS  # noqa: E402

from casmi.candidates.trust import _z, library_aggregates  # noqa: E402

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
CONDS = ["c1", "c2", "c2-far"]
FEATS = ["mean", "wmax1", "wmax3", "wmax6", "top1"]


def fp(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return GEN.GetFingerprint(m) if m is not None else None


def tan(a, bs):
    if a is None:
        return np.zeros(len(bs))
    ok = [i for i, b in enumerate(bs) if b is not None]
    out = np.zeros(len(bs))
    if ok:
        out[ok] = DataStructs.BulkTanimotoSimilarity(a, [bs[i] for i in ok])
    return out


def rr_of(order: list[int], ans: np.ndarray) -> float:
    for k, i in enumerate(order[:25]):
        if ans[i]:
            return 1.0 / (k + 1)
    return 0.0


def order_with_hits(score, L, nref, rule: str) -> list[int]:
    by = list(np.argsort(-score, kind="stable"))
    if rule == "W":
        return by
    hit = np.isfinite(L) & (L >= 0.7)
    mrank = np.empty(len(score), int)
    mrank[by] = np.arange(1, len(score) + 1)
    strong = hit.copy()
    if rule in ("R1", "R3"):
        strong &= mrank <= 3
    if rule in ("R2", "R3"):
        strong &= (L >= 0.8) & (nref > 10)
    first = [i for i in np.flatnonzero(strong)[np.argsort(-L[strong], kind="stable")]]
    late = [i for i in np.flatnonzero(hit & ~strong)[np.argsort(-L[hit & ~strong], kind="stable")]]
    rest = [i for i in by if not hit[i]]
    if not first and late:  # weak hits only: window leader keeps slot 1, hits from slot 2
        return rest[:1] + late + rest[1:]
    return first + late + rest


def load():
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    w = w[w.qid.isin(set(w[w.is_answer].qid))]
    pairs = pd.read_parquet("artifacts/cache/rk_026r_pairs_ent.parquet")
    an = pd.read_parquet("build/analogs_rk_026r.parquet")
    db = pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                       filters=[("ik14", "in", sorted(set(w.ik14)))]).to_pandas()  # fmt: skip
    smi = dict(zip(db.ik14, db.smiles, strict=True))
    out = []
    for q, g in w.groupby("qid"):
        g = g.reset_index(drop=True)
        meta = json.loads(g.spec_meta.iloc[0])
        cfp = [fp(smi.get(k)) for k in g.ik14]
        ai = int(np.flatnonzero(g.is_answer)[0])
        t_ans = tan(cfp[ai], cfp)  # candidates vs answer
        t_ans[ai] = 1.0
        far = set(g.ik14[t_ans >= 0.7])
        a = an[an.qid == q].reset_index(drop=True)
        afp = [fp(s) for s in a.smiles]
        a_far = tan(cfp[ai], afp) >= 0.7 if len(a) else np.zeros(0, bool)
        T = np.array([tan(c, afp) for c in cfp]) if len(a) else np.zeros((len(g), 0))
        pq_ = pairs[pairs.qid == q]
        for cond in CONDS:
            cols = ["qid", "ik14", "split", "is_answer", "final", "sim1", "sim2", "phys", "fw"]
            c = g[cols].copy()
            c["cond"] = cond
            p = pq_
            keep_a = np.ones(len(a), bool)
            if cond == "c2":
                p = pq_[~pq_.ik14.isin(set(g.ik14[g.is_answer]))]
            elif cond == "c2-far":
                p = pq_[~pq_.ik14.isin(far)]
                keep_a = ~a_far
            lf = library_aggregates(p, meta["adducts"]).reindex(g.ik14)
            c["L"] = lf.L_cos.to_numpy(float) if "L_cos" in lf else np.nan
            c["nref"] = np.expm1(lf.n_ref.to_numpy(float)) if "n_ref" in lf else 0.0
            s = a.sim.to_numpy(float)[keep_a]
            Tk = T[:, keep_a]
            c["best_sim"] = s[0] if len(s) else 0.0
            c["n_an"] = len(s)
            if len(s):
                w4 = s**4
                c["mean"] = (Tk * w4).sum(1) / w4.sum()
                for pw in (1, 3, 6):
                    c[f"wmax{pw}"] = (Tk * s**pw).max(1)
                c["top1"] = Tk[:, 0]
                c["tmax"] = Tk.max(1)
            else:
                for f in [*FEATS, "tmax"]:
                    c[f] = 0.0
            c["n_spec"], c["frac_neg"] = len(meta["modes"]), np.mean(
                [m == "negative" for m in meta["modes"]])  # fmt: skip
            out.append(c)
    return pd.concat(out, ignore_index=True)


def table(res: pd.DataFrame, cols: list[str], title: str) -> None:
    print(f"\n{title}; MRR@25 (higher better)")
    t = res.groupby(["split", "cond"])[cols].mean().T
    t.columns = [f"{a.replace('_holdout', '')} {b}" for a, b in t.columns]
    h = res[res.split != "np_tune"].groupby("cond")[cols].mean().T
    for s in (0.15, 0.4):
        t[f"holdouts mix {s:.0%}"] = s * h["c1"] + (1 - s) * h["c2-far"]
    print(t.round(3).to_string())


def main() -> None:
    d = load()
    d["z_final"] = d.groupby(["qid", "cond"]).final.transform(lambda v: _z(v.to_numpy(float)))
    for f in FEATS:
        d[f"z_{f}"] = d.groupby(["qid", "cond"])[f].transform(lambda v: _z(v.to_numpy(float)))
    groups = list(d.groupby(["qid", "cond"], sort=False))

    # A. hits rules on the 026r score
    rows = []
    for (q, cond), g in groups:
        sc, L, nr, ans = (g.final.to_numpy(float), g.L.to_numpy(float), g.nref.to_numpy(float),
                          g.is_answer.to_numpy())  # fmt: skip
        r = {"qid": q, "cond": cond, "split": g.split.iloc[0]}
        for rule in ("R0", "W", "R1", "R2", "R3"):
            r[rule] = rr_of(order_with_hits(sc, L, nr, rule), ans)
        rows.append(r)
    A = pd.DataFrame(rows)
    table(A, ["R0", "W", "R1", "R2", "R3"], "A. hits rules on the 026r score (R0 = 026r)")

    # B. analog gate, tuned on np_tune (mean of c2 and c2-far, window only)
    def run_b(f, wt, tau, rule):
        out = []
        for _key, g in groups:
            sc = g.z_final.to_numpy(float)
            if g.best_sim.iloc[0] >= tau:
                sc = sc + wt * g[f"z_{f}"].to_numpy(float)
            out.append(rr_of(order_with_hits(sc, g.L.to_numpy(float), g.nref.to_numpy(float),
                                             rule), g.is_answer.to_numpy()))  # fmt: skip
        return np.array(out)

    meta = pd.DataFrame([{"qid": q, "cond": c, "split": g.split.iloc[0]} for (q, c), g in groups])
    tune = (meta.split == "np_tune") & meta.cond.isin(["c2", "c2-far"])
    grid = []
    for f, wt, tau in itertools.product(FEATS, (0.25, 0.5, 1.0, 2.0), (0.0, 0.6, 0.7, 0.8, 0.9)):
        grid.append((run_b(f, wt, tau, "W")[tune.to_numpy()].mean(), f, wt, tau))
    grid.sort(reverse=True)
    print("\nB. np_tune (c2, c2-far mean) best settings:",
          "; ".join(f"{f} w {wt} tau {tau}: {v:.3f}" for v, f, wt, tau in grid[:6]))  # fmt: skip
    best_of = {}
    for _v, f, wt, tau in grid:
        best_of.setdefault(f, (wt, tau))
    B = meta.copy()
    B["W"] = A["W"].to_numpy()
    B["026w-like (mean, w 0.5, no gate)"] = run_b("mean", 0.5, 0.0, "W")
    for f, (wt, tau) in best_of.items():
        B[f"{f} w {wt} tau {tau}"] = run_b(f, wt, tau, "W")
    v, f, wt, tau = grid[0]
    for rule in ("R0", "R3"):
        B[f"best ({f}) + {rule}"] = run_b(f, wt, tau, rule)
    table(B, [c for c in B.columns if c not in ("qid", "cond", "split")],
          "B. analog gate (window only unless + rule)")

    # C. learned: model terms (no prior) + analog features, 5-fold CV by query
    base = ["z_final", "sim1", "sim2", "phys", "fw", "n_spec", "frac_neg"]
    an_f = [*FEATS, "tmax", "best_sim", "n_an", *[f"z_{f}" for f in FEATS]]
    d["gid"] = d.qid + "|" + d.cond
    d = d.sort_values("gid", kind="stable").reset_index(drop=True)
    qids = np.array(sorted(d.qid.unique()))
    fold = dict(zip(qids, np.random.default_rng(0).integers(0, 5, len(qids)), strict=True))
    d["fold"] = d.qid.map(fold)
    C = []
    preds = {}
    for name, feats in (("terms", base), ("terms + analog", base + an_f)):
        pred = np.zeros(len(d))
        for k in range(5):
            tr, te = d[d.fold != k], (d.fold == k).to_numpy()
            ds = lgb.Dataset(tr[feats].to_numpy(float), label=tr.is_answer.astype(int).to_numpy(),
                             group=tr.groupby("gid", sort=False).size().to_numpy())  # fmt: skip
            pred[te] = lgb.train(PARAMS, ds, num_boost_round=ROUNDS).predict(
                d.loc[te, feats].to_numpy(float))  # fmt: skip
        preds[name] = pred
    for _gid, g in d.groupby("gid", sort=False):
        ix = g.index.to_numpy()
        r = {"qid": g.qid.iloc[0], "cond": g.cond.iloc[0], "split": g.split.iloc[0]}
        L, nr, ans = g.L.to_numpy(float), g.nref.to_numpy(float), g.is_answer.to_numpy()
        r["W"] = rr_of(order_with_hits(g.final.to_numpy(float), L, nr, "W"), ans)
        for name, p in preds.items():
            for rule in ("W", "R3"):
                r[f"learned {name}, {rule}"] = rr_of(order_with_hits(p[ix], L, nr, rule), ans)
        C.append(r)
    C = pd.DataFrame(C)
    table(C, [c for c in C.columns if c not in ("qid", "cond", "split")],
          "C. learned (5-fold CV), window only (W) or with hits rule R3")
    pd.concat([A.assign(part="A"), B.assign(part="B"), C.assign(part="C")]).to_csv(
        "build/hits_analog_eval_cells.csv", index=False)  # fmt: skip


if __name__ == "__main__":
    main()

"""Per-model rank of the answer on validation windows, rank correlations between the models, and a
tiny learned rank combiner (user request 2026-11-27).

Input: diag window parquet with sim1 (first model), sim2 (second model), phys (Learned Physics),
fw (formula-word; both NaN outside the rescored top) and sim (the pipeline's z-sum). All ranks are
taken inside the rescored top (--top, 64 = the pipeline's), where all four models have a score;
queries whose answer is outside the top are counted separately.

1. Rank of the answer per model: rank-1 / top-5 / top-25 share, median rank, MRR@25
   (0-1, higher better; median rank lower better), plus the oracle "any model has it at rank 1".
2. Correlations: Spearman between the models' answer ranks, and the mean within-query Spearman
   between the models' orders of all top candidates (1 = identical orders).
3. Combiner: per candidate the 4 reciprocal ranks (variant rr) or 4 reciprocal ranks + 4
   within-query z-scores (rr+z) -> MLP (8 hidden) -> softmax over the query's candidates
   (listwise cross-entropy = probability of being the answer). 5-fold cross-validation over
   queries (both splits pooled, folds by query), out-of-fold top-1 / MRR vs the z-sum.

    python scripts/model_rank_table.py artifacts/cmp/rankfuse_026r.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from casmi import chem

MODELS = ("sim1", "sim2", "phys", "fw", "sim")
NAMES = {"sim1": "Dcut", "sim2": "Dphys", "phys": "Learned Physics", "fw": "formula-word",
         "sim": "z-sum (pipeline)"}  # fmt: skip
BASE = MODELS[:4]


def rank_of(v: np.ndarray) -> np.ndarray:
    v = np.where(np.isfinite(v), v, -np.inf)
    r = np.empty(len(v), int)
    r[np.argsort(-v, kind="stable")] = np.arange(1, len(v) + 1)
    return r


def zs(v: np.ndarray) -> np.ndarray:
    v = np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0.0)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else np.zeros_like(v)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def queries(w: pd.DataFrame, top_n: int):
    """Yield (split, qid, ranks [models x top], z [base x top], answer mask) per query."""
    for (sp, q), g in w.groupby(["split", "qid"], sort=False):
        g = g.drop_duplicates("ik14")
        g = g[np.isfinite(g.fw.to_numpy(float))]  # the rescored top (LP is NaN above 60 atoms)
        g = g.nlargest(min(top_n, len(g)), "sim")
        ans = g.is_answer.to_numpy(bool)
        rk = np.array([rank_of(g[m].to_numpy(float)) for m in MODELS])
        z = np.array([zs(g[m].to_numpy(float)) for m in BASE])
        yield sp, q, rk, z, ans


def query_meta() -> pd.DataFrame:
    """qid -> number of query spectra and share of positive-mode spectra (evaluate.py builds a
    query from all is_query rows of one structure; qid = q_<ik14>). The learned ranker reranks
    with at most rerank_max_spectra (4) of them."""
    rows = pd.read_parquet("artifacts/rows_cache.parquet", columns=["ik14", "ionization_mode"])
    q = pd.read_parquet("artifacts/splits/row_assign.parquet", columns=["is_query"]).is_query
    rows = rows[q.to_numpy()]
    pos = rows.ionization_mode.astype(str).str.lower().str.startswith("pos")
    g = pos.groupby(rows.ik14.to_numpy())
    m = pd.DataFrame({"n_spec": g.size(), "frac_pos": g.mean()})
    m.index = "q_" + m.index.astype(str)
    return m


def fit_combiner(X, Y, Xte, feats, epochs=300, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(feats, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        pairs = zip(X, Y, strict=True)
        loss = sum(-torch.log_softmax(net(x).squeeze(-1), 0)[y].logsumexp(0) for x, y in pairs)
        (loss / len(X)).backward()
        opt.step()
    with torch.no_grad():
        return [net(x).squeeze(-1).numpy() for x in Xte]


def per_compound(w: pd.DataFrame, meta: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """One row per validation compound: the answer's rank under each model. Dcut, Dphys and the
    z-sum rank the whole +-10 ppm window; Learned Physics and formula-word only score the top
    top_n of the first stage, so their rank is within that top (NaN when the answer is below it).
    Rank NaN everywhere = answer not in the window."""
    out = []
    for (sp, q), g in w.groupby(["split", "qid"], sort=False):
        g = g.drop_duplicates("ik14")
        ans = g.is_answer.to_numpy(bool)
        f = g.formula[g.is_answer].iloc[0] if ans.any() else ""
        r = {"split": sp, "ik14": q[2:], "formula": f,
             "mass": round(chem.formula_mass(f), 2) if f else np.nan, "window": len(g)}  # fmt: skip
        for m in ("sim1", "sim2", "sim"):
            r[NAMES[m]] = rank_of(g[m].to_numpy(float))[ans].min() if ans.any() else np.nan
        for m in ("phys", "fw"):  # each rescorer over the rows it scored
            t = g[np.isfinite(g[m].to_numpy(float))]
            ta = t.is_answer.to_numpy(bool)
            r[NAMES[m]] = rank_of(t[m].to_numpy(float))[ta].min() if ta.any() else np.nan
        r["n_same_formula"] = int((g.formula == g.formula[g.is_answer].iloc[0]).sum()) - 1 \
            if ans.any() else np.nan
        out.append(r)
    d = pd.DataFrame(out)
    m = meta.reindex("q_" + d.ik14)
    d.insert(5, "n_spec", m.n_spec.to_numpy())
    d.insert(6, "frac_pos", m.frac_pos.round(2).to_numpy())
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--top", type=int, default=64)
    a = ap.parse_args()
    w = pd.read_parquet(a.path)
    w = w[[c for c in w.columns if c in {"split", "qid", "ik14", "formula", "is_answer", *MODELS}]]
    data, missing = [], {}
    for sp, q, rk, z, ans in queries(w, a.top):
        if ans.any():
            data.append((sp, q, rk, z, ans))
        else:
            missing[sp] = missing.get(sp, 0) + 1
    rec = pd.DataFrame([{"split": sp, "qid": q, **{m: rk[i][ans].min() for i, m in
                         enumerate(MODELS)}} for sp, q, rk, z, ans in data])  # fmt: skip

    print(f"answer rank inside the rescored top {a.top} (all 4 models scored there)")
    for sp, g in rec.groupby("split"):
        n_out = missing.get(sp, 0)
        print(f"\n{sp}: {len(g)} queries with the answer in the top {a.top}; {n_out} without "
              f"(not in the window or below the top)")  # fmt: skip
        print(f"  {'model':18s} rank-1  top-5  top-25  median rank  MRR@25   (higher better; "
              "median lower better)")  # fmt: skip
        for m in MODELS:
            r = g[m].to_numpy()
            mrr = np.where(r <= 25, 1 / r, 0).mean()
            print(f"  {NAMES[m]:18s} {(r == 1).mean():6.3f} {(r <= 5).mean():6.3f} "
                  f"{(r <= 25).mean():7.3f} {np.median(r):12.1f} {mrr:7.3f}")  # fmt: skip
        anyone = (g[list(BASE)].min(axis=1) == 1).mean()
        print(f"  {'oracle: any of 4':18s} {anyone:6.3f}   (share where at least one model "
              "has the answer at rank 1)")  # fmt: skip
        c = pd.DataFrame({NAMES[m]: g[m].rank() for m in BASE}).corr()
        print("  Spearman between the models' answer ranks:")
        print("    " + c.round(2).to_string().replace("\n", "\n    "))

    meta = query_meta().reindex(rec.qid)
    rec["n_spec"], rec["frac_pos"] = meta.n_spec.to_numpy(), meta.frac_pos.to_numpy()
    rec["spectra"] = pd.cut(rec.n_spec, [0, 1, 3, 7, np.inf], labels=["1", "2-3", "4-7", "8+"])
    rec["polarity"] = np.select([rec.frac_pos == 1, rec.frac_pos == 0], ["all positive",
                                "all negative"], "mixed")  # fmt: skip
    pc = per_compound(w, query_meta(), a.top)
    pc.to_csv("build/model_rank_per_compound.csv", index=False)
    with open("build/model_rank_per_compound.txt", "w") as fh:
        fh.write("answer rank per compound (1 = best; Dcut / Dphys / z-sum over the whole window, "
                 f"Learned Physics / formula-word within the top {a.top}; blank = not reached)\n")
        show = pc.assign(ik14=pc.ik14.str[:5])
        fh.write(show.sort_values(["split", "z-sum (pipeline)"]).to_string(index=False,
                 na_rep="-", float_format=lambda x: f"{x:g}"))  # fmt: skip
    print(f"per-compound table: build/model_rank_per_compound.txt ({len(pc)} compounds)")
    print("\nby number of query spectra and polarity, both splits pooled: n queries, rank-1 share "
          "per model (0-1, higher better)")  # fmt: skip
    for col in ("spectra", "polarity"):
        rows = []
        for key, g in rec.groupby(col, observed=True):
            rows.append({col: key, "n": len(g), **{NAMES[m]: (g[m] == 1).mean() for m in MODELS},
                         "oracle": (g[list(BASE)].min(axis=1) == 1).mean()})  # fmt: skip
        print("  " + pd.DataFrame(rows).round(3).to_string(index=False).replace("\n", "\n  "))
    print(f"  share of positive-mode spectra per query: mean {rec.frac_pos.mean():.2f}; "
          f"queries with >= 1 negative spectrum {(rec.frac_pos < 1).mean():.1%}")

    print("\nmean within-query Spearman between the models' orders of all top candidates "
          "(1 = identical order)")  # fmt: skip
    for sp in sorted({d[0] for d in data}):
        rks = [d[2] for d in data if d[0] == sp]
        m = np.array([[np.nanmean([spearman(r[i], r[j]) for r in rks]) for j in range(4)]
                      for i in range(4)])  # fmt: skip
        print(f"  {sp}")
        print("    " + pd.DataFrame(m, index=[NAMES[x] for x in BASE],
              columns=[NAMES[x] for x in BASE]).round(2).to_string().replace("\n", "\n    "))

    # combiner, 5-fold over queries
    rng = np.random.default_rng(0)
    fold = rng.integers(0, 5, len(data))
    feats = {"rr": lambda rk, z: (1.0 / rk[:4]).T,
             "rr+z": lambda rk, z: np.concatenate([(1.0 / rk[:4]).T, z.T], 1),
             # + each model's margin (its top z minus its second z), the same for all candidates
             "rr+z+m": lambda rk, z: np.concatenate([(1.0 / rk[:4]).T, z.T, np.broadcast_to(
                 np.sort(z, 1)[:, ::-1][:, :2] @ np.array([1.0, -1.0]), (z.shape[1], 4))], 1)}
    out = {"zsum": [d[2][4] for d in data]}
    for name, f in feats.items():
        X = [torch.tensor(f(d[2], d[3]), dtype=torch.float32) for d in data]
        Y = [torch.tensor(np.flatnonzero(d[4])) for d in data]
        pred = [None] * len(data)
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            p = fit_combiner([X[i] for i in tr], [Y[i] for i in tr], [X[i] for i in te],
                             X[0].shape[1])  # fmt: skip
            for i, s in zip(te, p, strict=True):
                pred[i] = rank_of(s)
        out[name] = pred
    print("\ncombiner, out-of-fold (5 folds over queries, splits pooled); top-1 / MRR@25 inside "
          "the top (0-1, higher better), [paired diff vs z-sum, 95 % CI]")  # fmt: skip
    rows = []
    for name, rks in out.items():
        for d, r in zip(data, rks, strict=True):
            rr = r[d[4]].min()
            rows.append({"split": d[0], "qid": d[1], "v": name, "top1": float(rr == 1),
                         "mrr": 1 / rr if rr <= 25 else 0.0})  # fmt: skip
    r = pd.DataFrame(rows)
    for sp, gs in r.groupby("split"):
        b = gs[gs.v == "zsum"].set_index("qid")
        print(f"  {sp}")
        for name, gv in gs.groupby("v", sort=False):
            v = gv.set_index("qid").loc[b.index]
            cells = []
            for col in ("top1", "mrr"):
                dd = (v[col] - b[col]).to_numpy()
                bs = [rng.choice(dd, len(dd)).mean() for _ in range(1000)]
                cells.append(f"{v[col].mean():.3f} [{dd.mean():+.3f}; "
                             f"{np.percentile(bs, 2.5):+.3f}..{np.percentile(bs, 97.5):+.3f}]")
            print(f"    {name:6s} top1 {cells[0]}   mrr {cells[1]}")


if __name__ == "__main__":
    main()

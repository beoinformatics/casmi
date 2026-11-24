"""Cascade test: re-rank the top 10 (by Learned Physics w256) with Simple Physics at depth 3.

Stage 1 = the w256 gate's curve_ll (build/gate_w256s.parquet). Stage 2, top K only: Simple Physics
log-likelihood (bond weights; casmi.physics, frag_select by weight) at depth 2 and depth 3, the
same settings otherwise; the depth-2 run is the control (it isolates the third cleavage step).
Re-rank inside the top K by z(curve_ll) + lam * z(base_ll_d); candidates below K keep their place.

    python scripts/depth3_rerank.py --k 10 --workers 4
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.bondtable import energy_per_dof  # noqa: E402
from casmi.io import low_precision  # noqa: E402
from casmi.physics import PhysicsScorer  # noqa: E402
from casmi.similarity import aligned, log_likelihood  # noqa: E402

PHYS = "artifacts/models/physics_v1"


def init(queries):
    global _SC, _Q
    _SC = PhysicsScorer(
        f"{PHYS}/bond_barriers",
        bond_table=f"{PHYS}/bond_table_x.parquet",
        variants=f"{PHYS}/variants.json",
        cache_size=4,
        frag_select=True,
    )
    _Q = pickle.load(open(queries, "rb"))


def one(job):
    qid, top = job  # top: list of (ik14, smiles)
    spectra = [s for s in _Q[qid][0] if len(s[0]) and not low_precision(s[0])]
    out = []
    for ik, smi in top:
        row = {"qid": qid, "ik14": ik}
        for d in (2, 3):
            t = _SC.table(smi, d)
            if t is None:
                row[f"ll{d}"] = np.nan
                continue
            ll = []
            for mz, it, prec, sign, ce in spectra:
                mz, it = np.asarray(mz, float), np.asarray(it, float)
                x = energy_per_dof(ce, prec, t.n_all)
                w = _SC.weights(t, smi, x, sign, ce)
                z, v = _SC.variants.sticks(t, sign, w, prec)
                ll.append(log_likelihood(*aligned(mz, it, z, v, prec)))
            row[f"ll{d}"] = float(np.nanmean(ll)) if ll else np.nan
            row[f"n{d}"] = len(t.depth)
        out.append(row)
    return out


def z(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    sd = x[ok].std() or 1.0
    return np.where(ok, (x - x[ok].mean()) / sd, -3.0)


def report(g, s, k):
    d = g.merge(s, on=["qid", "ik14"], how="left")
    rows = []
    for qid, q in d.groupby("qid"):
        a = q.is_answer.values
        if not a.any():
            continue
        base = np.nan_to_num(q.curve_ll.values.astype(float), nan=-np.inf)
        order = np.argsort(-base, kind="stable")
        rec = {"qid": qid, "split": q.split.iloc[0]}
        for name, col, lam in [("stage 1 only", None, 0)] + [
            (f"d{dd} lam {lam}", f"ll{dd}", lam) for dd in (2, 3) for lam in (0.5, 1.0, 2.0)
        ]:
            sc = base.copy()
            if col:
                top = order[:k]
                comb = z(base[top]) + lam * z(q[col].values[top])
                # keep the top K above everything else; re-order inside
                sc[top] = 1e6 + comb
            t = sc[a].max()
            rec[name] = 1 / (1 + (sc > t).sum())
        rows.append(rec)
    r = pd.DataFrame(rows)
    cols = [c for c in r.columns if c not in ("qid", "split")]
    print(f"{len(r)} queries; within-formula MRR (0-1, higher is better), top {k} re-ranked")
    out = pd.concat([r[cols].mean().rename("all")] + [v[cols].mean().rename(n) for n, v in r.groupby("split")], axis=1)
    print(out.round(3).to_string())
    rng = np.random.default_rng(0)
    for lam in (0.5, 1.0, 2.0):
        dd = (r[f"d3 lam {lam}"] - r[f"d2 lam {lam}"]).values
        bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
        print(f"d3 - d2 at lam {lam}: {dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--gate", default="build/gate_w256s.parquet")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="build/depth3_rerank.parquet")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    g = pd.read_parquet(a.gate, columns=["qid", "ik14", "skipped", "curve_ll"])
    g = g[~g.skipped.astype(bool)]
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer"])
    g = g.merge(w, on=["qid", "ik14"])
    out = Path(a.out)
    part = out.with_suffix(".partial.parquet")
    if not a.report_only:
        Q = pickle.load(open(a.queries, "rb"))
        rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
        done = {r["qid"] for r in rows}
        jobs = []
        for qid, q in g.groupby("qid"):
            if qid in done or not q.is_answer.any():
                continue
            smi = dict(Q[qid][1])
            top = q.sort_values("curve_ll", ascending=False).ik14.values[: a.k]
            jobs.append((qid, [(ik, smi[ik]) for ik in top]))
        jobs = jobs[: a.limit or None]
        t0 = time.time()
        with Pool(a.workers, initializer=init, initargs=(a.queries,)) as p:
            for n, r in enumerate(p.imap_unordered(one, jobs), 1):
                rows += r
                if n % 25 == 0:
                    pd.DataFrame(rows).to_parquet(part)
                    print(f"{n}/{len(jobs)} queries, {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(rows).to_parquet(out)
    s = pd.read_parquet(out)
    report(g, s, a.k)


if __name__ == "__main__":
    main()

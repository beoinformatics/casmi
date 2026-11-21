"""Step 0 of meta/plan_phantom_ions.md: upper bound for a better H-shift prior / two-cut weight.

Scores every within-formula gate candidate with the physics scorer under variants:

  base       the shipped scorer (must reproduce the stored cos_vAll)
  h_oracle   H-shift prior per depth taken from the query's TRUE structure (leaks the truth:
             an upper bound, not a result)
  h_depth    one H-shift prior per polarity x depth, pooled over the gate truths (optimistic)
  w2_X       two-cut fragments' weight x X (0 = single cuts only)
  h_depth_w2_0.3   both

Input: artifacts/cmp/hshift_truth.parquet (matched shifts of the true structures).

  python scripts/hshift_bound.py --workers 3
"""

from __future__ import annotations

import argparse
import dataclasses
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.bondtable import energy_per_dof
from casmi.physics import PhysicsScorer, cosine

LAMBDAS = (0.3, 0.1, 0.0)
PSEUDO = 5.0
_SC = _Q = _GLOB = _ORA = None


class DepthPrior(dict):
    """Stands in for Variants._hp: any key 'pol|dN|...' resolves to the (pol, depth) row."""

    def __init__(self, rows: dict):
        super().__init__()
        self.rows = rows

    def __contains__(self, key) -> bool:
        return True

    def __getitem__(self, key):
        pol, d = key.split("|")[:2]
        return self.rows[(pol, min(int(d[1:]), 2))]


def counts(d: pd.DataFrame) -> dict:
    """{(pol, depth): 7 counts} from matched shifts; unambiguous matches when there are any."""
    out = {}
    for (sign, depth), g in d.groupby(["sign", d.depth.clip(upper=2)]):
        u = g[~g.amb] if (~g.amb).any() else g
        out[("+" if sign > 0 else "-", int(depth))] = np.bincount(u.k + 3, minlength=7).astype(
            float
        )
    return out


def init(phys: str, queries: str, shifts: str) -> None:
    global _SC, _Q, _GLOB, _ORA
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=8,
    )
    with open(queries, "rb") as f:
        _Q = pickle.load(f)
    d = pd.read_parquet(shifts)
    g = counts(d)
    _GLOB = {
        (p, k): (g.get((p, k), np.zeros(7)) + 1.0) / (g.get((p, k), np.zeros(7)).sum() + 7.0)
        for p in "+-"
        for k in (1, 2)
    }
    _ORA = {}
    for qid, x in d.groupby("qid"):
        c = counts(x)
        _ORA[qid] = {
            key: (c.get(key, np.zeros(7)) + PSEUDO * _GLOB[key])
            / (c.get(key, np.zeros(7)).sum() + PSEUDO)
            for key in _GLOB
        }


def one_query(qid: str) -> list[dict]:
    spectra, cands = _Q[qid]
    var = _SC.variants
    base_hp = var._hp
    out = []
    for ik, smi in cands:
        t = _SC.table(smi)
        row = {"qid": qid, "ik14": ik}
        if t is None:
            out.append(row)
            continue
        td = dataclasses.replace(
            t, hkeys=[f"d{int(d)}|{k}" for d, k in zip(t.depth, t.hkeys, strict=True)]
        )
        deep = t.depth >= 2
        acc: dict[str, list] = {}
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            w = _SC.weights(t, smi, energy_per_dof(ce, prec, t.n_all), sign, ce)

            def sc(tab, wt, hp, mz=mz, it=it, prec=prec, sign=sign):
                var._hp = hp
                try:
                    return cosine(mz, it, *var.sticks(tab, sign, wt, prec), prec)
                finally:
                    var._hp = base_hp

            acc.setdefault("base", []).append(sc(t, w, base_hp))
            if qid in _ORA:
                acc.setdefault("h_oracle", []).append(sc(td, w, DepthPrior(_ORA[qid])))
            acc.setdefault("h_depth", []).append(sc(td, w, DepthPrior(_GLOB)))
            for lam in LAMBDAS:
                acc.setdefault(f"w2_{lam}", []).append(sc(t, np.where(deep, lam * w, w), base_hp))
            w3 = np.where(deep, 0.3 * w, w)
            acc.setdefault("h_depth_w2_0.3", []).append(sc(td, w3, DepthPrior(_GLOB)))
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--shifts", default="artifacts/cmp/hshift_truth.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/hshift_bound.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries, a.shifts)) as pool:
        for n, res in enumerate(pool.imap_unordered(one_query, todo)):
            rows += res
            if n % 25 == 24:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n + 1}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

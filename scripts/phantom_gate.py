"""Within-formula gate: a stronger penalty on phantom ions (predicted weight that lands on no
observed peak).

Per spectrum the physics cosine factorises as sqrt(M) * sqrt(Q) * rho (scripts/physics_residual.py),
Q = share of the in-range predicted weight within tolerance of an observed peak. Variant pen_g
scores cosine * Q^(g - 0.5), i.e. sqrt(M) * Q^g * rho: g = 0.5 is today's scorer, larger g
penalises phantoms harder. Scale-free (Q is a share), so spectra and candidates stay comparable.
Variant miss_d scores cosine * M^(d - 0.5): M = share of the observed intensity on peaks with a
predicted ion; larger d penalises observed peaks the candidate cannot explain (user, 2026-11-21:
fragments are enumerated comprehensively, so an unexplained peak should cost). both_g_d: both.
Report with scripts/hshift_bound_report.py --bound <out>.

  python scripts/phantom_gate.py --workers 2
"""

from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.bondtable import energy_per_dof
from casmi.physics import DA, LOW, PPM, PhysicsScorer, cosine

GAMMAS = (0.75, 1.0, 1.5)
DELTAS = (1.0, 1.5, 2.0)
_SC = _Q = None


def init(phys: str, queries: str) -> None:
    global _SC, _Q
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=8,
    )
    with open(queries, "rb") as f:
        _Q = pickle.load(f)


def matched_share(mz: np.ndarray, prec: float, smz: np.ndarray, swt: np.ndarray) -> float:
    obs = np.sort(mz[(mz >= LOW) & (mz < prec - 0.5)])
    keep = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[keep], swt[keep]
    if not len(obs) or swt.sum() <= 0:
        return 0.0
    tol = np.maximum(smz * PPM * 1e-6, DA)
    hit = np.searchsorted(obs, smz - tol) < np.searchsorted(obs, smz + tol, side="right")
    return float(swt[hit].sum() / swt.sum())


def explained_share(mz, it, prec: float, smz: np.ndarray) -> float:
    """M: share of the observed intensity (it are sqrt intensities) with a predicted ion."""
    ok = (mz >= LOW) & (mz < prec - 0.5)
    mz, inten = mz[ok], it[ok] ** 2
    keep = (smz >= LOW) & (smz < prec - 0.5)
    pred = np.sort(smz[keep])
    if not len(mz) or inten.sum() <= 0 or not len(pred):
        return 0.0
    tol = np.maximum(mz * PPM * 1e-6, DA)
    hit = np.searchsorted(pred, mz - tol) < np.searchsorted(pred, mz + tol, side="right")
    return float(inten[hit].sum() / inten.sum())


def one_query(qid: str) -> list[dict]:
    spectra, cands = _Q[qid]
    out = []
    for ik, smi in cands:
        row = {"qid": qid, "ik14": ik}
        t = _SC.table(smi)
        if t is None:
            out.append(row)
            continue
        acc: dict[str, list] = {}
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            w = _SC.weights(t, smi, energy_per_dof(ce, prec, t.n_all), sign, ce)
            smz, swt = _SC.variants.sticks(t, sign, w, prec)
            c = cosine(mz, it, smz, swt, prec)
            q = matched_share(mz, prec, smz, swt)
            acc.setdefault("base", []).append(c)
            m = explained_share(mz, it, prec, smz)
            for g in GAMMAS:
                acc.setdefault(f"pen_{g}", []).append(c * q ** (g - 0.5) if q > 0 else 0.0)
            for dd in DELTAS:
                acc.setdefault(f"miss_{dd}", []).append(c * m ** (dd - 0.5) if m > 0 else 0.0)
            for g, dd in ((1.0, 1.0), (1.0, 2.0)):
                v = c * q ** (g - 0.5) * m ** (dd - 0.5) if q > 0 and m > 0 else 0.0
                acc.setdefault(f"both_{g}_{dd}", []).append(v)
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/phantom_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries)) as pool:
        for n, res in enumerate(pool.imap_unordered(one_query, todo), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

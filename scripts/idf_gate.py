"""Within-formula gate: down-weight observed peaks that every candidate explains (user,
2026-11-21: rare signals are the informative ones; like filtering ribosomal RNA, or inverse
document frequency in text retrieval).

Per query and spectrum: share_j = fraction of the query's candidates with a predicted ion within
tolerance of observed peak j (today's scorer). Variant common_g weights the observed sqrt
intensities by (1 - share_j + 1/N)^g before the cosine (N candidates; the 1/N keeps peaks every
candidate explains from vanishing entirely); idf weights them by log((N + 1) / (df_j + 1)) + 1,
df_j = number of candidates explaining peak j. g = 0 is today's scorer. Report with
scripts/hshift_bound_report.py --bound <out>.

  python scripts/idf_gate.py --workers 4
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

GAMMAS = (0.5, 1.0, 2.0)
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


def explained(mz: np.ndarray, smz: np.ndarray) -> np.ndarray:
    """Observed peaks with a predicted ion within tolerance."""
    if not len(smz):
        return np.zeros(len(mz), bool)
    s = np.sort(smz)
    tol = np.maximum(mz * PPM * 1e-6, DA)
    return np.searchsorted(s, mz - tol) < np.searchsorted(s, mz + tol, side="right")


def one_query(qid: str) -> list[dict]:
    spectra, cands = _Q[qid]
    sticks = {}  # (candidate, spectrum) -> (smz, swt)
    tabs = {}
    for ci, (_, smi) in enumerate(cands):
        t = _SC.table(smi)
        tabs[ci] = t
        if t is None:
            continue
        for si, (mz, _it, prec, sign, ce) in enumerate(spectra):
            if not len(mz):
                continue
            w = _SC.weights(t, smi, energy_per_dof(ce, prec, t.n_all), sign, ce)
            sticks[(ci, si)] = _SC.variants.sticks(t, sign, w, prec)
    n = sum(t is not None for t in tabs.values())
    weights = {}
    for si, (mz, _it, prec, _sign, _ce) in enumerate(spectra):
        mz = np.asarray(mz, float)
        if not len(mz):
            continue
        df = np.zeros(len(mz))
        for ci in range(len(cands)):
            if (ci, si) in sticks:
                smz = sticks[(ci, si)][0]
                df += explained(mz, smz[(smz >= LOW) & (smz < prec - 0.5)])
        share = df / max(n, 1)
        w = {f"common_{g}": (1 - share + 1 / max(n, 1)) ** g for g in GAMMAS}
        w["idf"] = np.log((n + 1) / (df + 1)) + 1
        weights[si] = w
    out = []
    for ci, (ik, _) in enumerate(cands):
        row = {"qid": qid, "ik14": ik}
        acc: dict[str, list] = {}
        if tabs[ci] is not None:
            for si, (mz, it, prec, _sign, _ce) in enumerate(spectra):
                if (ci, si) not in sticks:
                    continue
                mz, it = np.asarray(mz, float), np.asarray(it, float)
                smz, swt = sticks[(ci, si)]
                acc.setdefault("base", []).append(cosine(mz, it, smz, swt, prec))
                for k, wk in weights[si].items():
                    acc.setdefault(k, []).append(cosine(mz, it * wk, smz, swt, prec))
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/idf_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries)) as pool:
        for k, res in enumerate(pool.imap_unordered(one_query, todo), 1):
            rows += res
            if k % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{k}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

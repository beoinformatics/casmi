"""Within-formula gate, experimental (user, 2026-11-21): remove globally common fragments.

Common pieces: identities seen (clean or shared peak) in >= 1 % of all training spectra
(artifacts/models/common_pieces_1pct.json, 54 pieces from the fragment table). Variant
"common_removed": in every candidate their predicted weight is set to 0, and every observed peak
within tolerance of one of their ions (H shifts -3..3, the spectrum's polarity) is dropped before
the cosine, the same for all candidates. "base" = today's scorer. Queries whose candidates exceed
--max-heavy heavy atoms are skipped (the hidden test has no such molecules; user, 2026-11-21).

  python scripts/common_gate.py --workers 1
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from casmi.bondtable import energy_per_dof
from casmi.formula import M_H, M_PROTON
from casmi.fragtable import identities
from casmi.physics import DA, KS, PPM, PhysicsScorer, cosine

_SC = _Q = _COMMON = _IONS = None


def piece_mass(ident: str) -> float:
    m = Chem.MolFromSmiles(ident, sanitize=False)
    m.UpdatePropertyCache(strict=False)
    tab = Chem.GetPeriodicTable()
    return sum(
        tab.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * M_H
        for a in m.GetAtoms()
    )


def init(phys: str, queries: str, common: str) -> None:
    global _SC, _Q, _COMMON, _IONS
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=4,
    )
    with open(queries, "rb") as f:
        _Q = pickle.load(f)
    _COMMON = set(json.loads(Path(common).read_text()))
    masses = np.array([piece_mass(s) for s in _COMMON])
    _IONS = {
        s: np.sort((masses[:, None] + s * M_PROTON + KS[None, :] * M_H).ravel())
        for s in (1.0, -1.0)
    }


def drop_common_peaks(mz, it, sign):
    ions = _IONS[1.0 if sign > 0 else -1.0]
    tol = np.maximum(mz * PPM * 1e-6, DA)
    hit = np.searchsorted(ions, mz - tol) < np.searchsorted(ions, mz + tol, side="right")
    return mz[~hit], it[~hit]


def one_query(job) -> list[dict]:
    qid, max_heavy = job
    spectra, cands = _Q[qid]
    mols = [Chem.MolFromSmiles(s) for _, s in cands]
    if any(m is not None and m.GetNumAtoms() > max_heavy for m in mols):
        return [{"qid": qid, "ik14": ik, "skipped": True} for ik, _ in cands]
    out = []
    for ik, smi in cands:
        row = {"qid": qid, "ik14": ik, "skipped": False}
        t = _SC.table(smi)
        if t is None:
            out.append(row)
            continue
        common = np.array([s in _COMMON for s in identities(t)])
        acc: dict[str, list] = {}
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            w = _SC.weights(t, smi, energy_per_dof(ce, prec, t.n_all), sign, ce)
            acc.setdefault("base", []).append(
                cosine(mz, it, *_SC.variants.sticks(t, sign, w, prec), prec)
            )
            mz2, it2 = drop_common_peaks(mz, it, sign)
            w2 = np.where(common, 0.0, w)
            s = cosine(mz2, it2, *_SC.variants.sticks(t, sign, w2, prec), prec) if len(mz2) else 0
            acc.setdefault("common_removed", []).append(s)
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--common", default="artifacts/models/common_pieces_1pct.json")
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/common_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries, a.common)) as pool:
        jobs = [(q, a.max_heavy) for q in todo]
        for n, res in enumerate(pool.imap_unordered(one_query, jobs), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

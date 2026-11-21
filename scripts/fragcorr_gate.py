"""Within-formula gate for the per-fragment bond-weight correction (casmi.fragcorr) in the
physics scorer: variants {any, clean} x beta {0.5, 1}; base = today's scorer. Also writes the
coverage of each candidate's predicted weight by identity / loss / cut-site keys (plan step 2).
Report with scripts/hshift_bound_report.py --bound <out>.

  python scripts/fragcorr_gate.py --workers 4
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
from casmi.fragcorr import FragmentCorrection
from casmi.physics import LOW, PhysicsScorer, cosine

BETAS = (0.5, 1.0)
_SC = _Q = _FC = None


def init(phys: str, corr: str, queries: str) -> None:
    global _SC, _Q, _FC
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=8,
    )
    _FC = {v: FragmentCorrection(corr, v, cache_size=8) for v in ("any", "clean")}
    with open(queries, "rb") as f:
        _Q = pickle.load(f)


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
        for si, (mz, it, prec, sign, ce) in enumerate(spectra):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            w = _SC.weights(t, smi, energy_per_dof(ce, prec, t.n_all), sign, ce)
            acc.setdefault("base", []).append(
                cosine(mz, it, *_SC.variants.sticks(t, sign, w, prec), prec)
            )
            for v, fc in _FC.items():
                c = fc.factors(t, smi, sign > 0)
                for b in BETAS:
                    wc = w * c**b
                    s = cosine(mz, it, *_SC.variants.sticks(t, sign, wc, prec), prec)
                    acc.setdefault(f"{v}_{b}", []).append(s)
            if si == 0:  # coverage of the predicted in-range weight, first spectrum
                inr = (t.mass + sign * 1.007 >= LOW) & (t.mass + sign * 1.007 < prec - 0.5)
                wr = w * inr
                cov = _FC["any"].coverage(t, smi, sign > 0)
                for k, m in cov.items():
                    row[f"cov_{k}"] = float((wr * m).sum() / max(wr.sum(), 1e-300))
        out.append(row | {k: float(np.mean(x)) for k, x in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--corr", default="artifacts/models/fragcorr_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/fragcorr_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.corr, a.queries)) as pool:
        for n, res in enumerate(pool.imap_unordered(one_query, todo), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

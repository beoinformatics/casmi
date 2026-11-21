"""Within-formula gate for the learned H-shift profiles inside the physics scorer
(casmi.models.peakprofile via PhysicsScorer(profile=...)). Scores every gate candidate with the
shipped scorer (base) and with the learned profile at share 1.0 and 0.5; report with
scripts/hshift_bound_report.py --bound <out>.

  python scripts/profile_gate.py --workers 2
"""

from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch

from casmi.physics import PhysicsScorer

MIXES = (1.0, 0.5)
_SC = _Q = None


def init(phys: str, profile: str, queries: str) -> None:
    global _SC, _Q
    torch.set_num_threads(1)
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=8,
        profile=profile,
    )
    with open(queries, "rb") as f:
        _Q = pickle.load(f)


def one_query(qid: str) -> list[dict]:
    spectra, cands = _Q[qid]
    prof = _SC.profile
    out = []
    for ik, smi in cands:
        row = {"qid": qid, "ik14": ik}
        _SC.profile = None
        row["base"] = _SC.score(smi, spectra)
        _SC.profile = prof
        for a in MIXES:
            _SC.profile_mix = a
            row[f"h_learned_{a}"] = _SC.score(smi, spectra)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--profile", default="artifacts/peakiso/profile_model.pt")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/profile_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.profile, a.queries)) as pool:
        for n, res in enumerate(pool.imap_unordered(one_query, todo), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

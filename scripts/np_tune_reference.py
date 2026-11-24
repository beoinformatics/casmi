"""Reference for the formula-word model's decision metric: Learned Physics (w256 by default) on
exactly the np_tune sets of scripts/train_formulaword.py (same truths, same DB isomers, same
spectra: np_tune_set with the same seed and sizes). Within-formula MRR, ties against the truth,
as the trainer computes it. Candidates Learned Physics cannot score (> 60 heavy atoms) get -inf;
the subset where all candidates are scorable is reported too.

    python scripts/np_tune_reference.py --workers 3
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_formulaword import np_tune_set  # noqa: E402

from casmi.learned_physics import LearnedPhysicsScorer  # noqa: E402

PHYS = "artifacts/models/physics_v1"
_SC = None
_T = None


def init(model, data, hide_ce=False):
    global _SC, _T
    _SC = LearnedPhysicsScorer(
        model, f"{PHYS}/bond_barriers", f"{PHYS}/bond_table_x.parquet", f"{PHYS}/variants.json"
    )
    _T = dict(np.load(Path(data) / "np_tune.npz"))
    if hide_ce:
        _T["ce"] = np.full_like(_T["ce"], -1.0)


def one(job):
    sid, cands, pick = job
    t = _T
    spectra = []
    for j in pick:
        n = int(t["n_peaks"][j])
        sign = 1.0 if t["positive"][j] else -1.0
        spectra.append(
            (
                t["mz"][j, :n],
                np.sqrt(t["share"][j, :n]),
                float(t["prec"][j]),
                sign,
                float(t["ce"][j]),
            )
        )
    s = np.array([_SC.score(smi, spectra) for smi, _f, _truth in cands])
    return sid, s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/models/fragcurvecomb_w256/ep9.pt")
    ap.add_argument("--data", default="artifacts/formula_words")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--timstof-only", action="store_true")
    ap.add_argument("--hide-ce", action="store_true")
    ap.add_argument("--n-iso", type=int, default=19)
    ap.add_argument("--tune-spectra", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    structs = pd.read_parquet(Path(a.data) / "structures.parquet").set_index("struct")
    tune, _ = np_tune_set(
        Path(a.data),
        structs,
        a.db,
        a.n_iso,
        a.tune_spectra,
        timstof_only=a.timstof_only,
        hide_ce=a.hide_ce,
    )
    rr, rr_ok = [], []
    with Pool(a.workers, initializer=init, initargs=(a.model, a.data, a.hide_ce)) as p:
        for n, (_sid, s) in enumerate(p.imap_unordered(one, tune), 1):
            ok = np.isfinite(s).all()
            s = np.nan_to_num(s, nan=-np.inf)
            r = 1.0 / (1 + int((s[1:] >= s[0]).sum()))
            rr.append(r)
            if ok:
                rr_ok.append(r)
            if n % 25 == 0:
                print(f"{n}/{len(tune)}: MRR so far {np.mean(rr):.4f}", flush=True)
    print(
        f"{a.model} on the np_tune sets: within-formula MRR {np.mean(rr):.4f} (n={len(rr)}); "
        f"all candidates scorable {np.mean(rr_ok):.4f} (n={len(rr_ok)})"
    )


if __name__ == "__main__":
    main()

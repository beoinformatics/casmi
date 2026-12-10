"""Is the SheetScorer inference path broken, or does SheetNet not transfer? (8 Dec)

Scores TRAINING structures (seen as positives during training) and held-out-family structures
through casmi.models.sheet_scorer.SheetScorer, each against 8 random same-formula pool structures
with a sheet, with one or several of its own library spectra. Real instruments and collision
energies from the training index are passed (the gate passes timsTOF / unknown energy); a second
pass uses the gate's defaults. MRR (0-1, higher is better) vs random order.

    python scripts/diag_sheetnet_trainpath.py --model M --sheets S [--n 300]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.candidates.library import SpectralLibrary
from casmi.models import featurize as feat
from casmi.models.sheet_scorer import SheetScorer


def rr(s) -> float:
    s = np.where(np.isfinite(s), s, -np.inf)
    r = 1 + int((s > s[0]).sum())
    return 1.0 / r if r <= 25 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--k", type=int, default=1, help="spectra per query")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    z = np.load("artifacts/train/index.npz")
    rows, struct, ce, inst = z["rows"], z["struct"], z["ce"], z["instrument"]
    db_ik = pq.read_table("artifacts/db/candidates.parquet", columns=["ik14"]).column("ik14").to_numpy(zero_copy_only=False)
    sm = pd.read_parquet("artifacts/train/struct_meta_pool.parquet").set_index("db_row")
    sc = SheetScorer(a.model, a.sheets, device="cpu")
    lib = SpectralLibrary("artifacts/library")
    pool = pq.read_table("artifacts/db_np/candidates.parquet", columns=["ik14", "formula"]).to_pandas()
    pool = pool[pool.ik14.isin(sc.store.index)]
    by_f = pool.groupby("formula").ik14.apply(np.array).to_dict()
    f_of = dict(zip(pool.ik14, pool.formula, strict=True))
    # training structures: in the training index, not excluded as validation relatives
    ok_struct = np.unique(struct)
    excl = sm.max_tan_val.reindex(ok_struct).fillna(0).to_numpy() >= 0.7
    cand = ok_struct[~excl]
    rng.shuffle(cand)
    order = np.argsort(struct, kind="stable")
    starts = np.searchsorted(struct[order], cand)
    out = []
    for s_i, st in zip(starts, cand, strict=True):
        ik = str(db_ik[st])
        if ik not in sc.store.index or ik not in f_of:
            continue
        rivals = [x for x in by_f.get(f_of[ik], []) if x != ik]
        if len(rivals) < 8:
            continue
        members = order[s_i : s_i + 50]
        members = members[struct[members] == st]
        if not len(members):
            continue
        pick = rng.choice(members, size=min(a.k, len(members)), replace=False)
        riv = list(rng.choice(rivals, size=8, replace=False))
        res = {}
        for mode in ("real", "gate_defaults"):
            specs, adducts = [], []
            for j in pick:
                r = int(rows[j])
                mz, it = lib.spectrum(r)
                add = str(lib.adduct_arr[r])
                e = float(ce[j]) if (mode == "real" and ce[j] >= 0) else np.nan
                specs.append((mz, it, float(lib.meta.precursor_mz.iat[r]), 1.0 if add.endswith("+") else -1.0, e))
                adducts.append(add)
            sc.adducts = adducts
            if mode == "real":
                sc.instrument = int(inst[pick[0]])
            else:
                sc.instrument = feat.INSTRUMENTS.index("timstof")
            s = sc.score_many_ik([ik, *riv], [""] * 9, specs)
            res[mode] = rr(s)
        out.append(res)
        if len(out) >= a.n:
            break
    d = pd.DataFrame(out)
    rnd = np.mean([1.0 / r for r in range(1, 10)])
    print(f"TRAINING structures (seen as positives), n {len(d)}, {a.k} spectrum per query, 8 random "
          f"same-formula rivals; MRR (higher better), random {rnd:.3f}")
    print(f"  real instrument / energy: {d.real.mean():.3f}")
    print(f"  gate defaults (timsTOF, energy unknown): {d.gate_defaults.mean():.3f}")


if __name__ == "__main__":
    main()

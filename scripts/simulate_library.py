"""Simulated training spectra for natural products without measured spectra (user-approved
prototype, 2026-11-19): COCONUT structures not in train get forward-model spectra
(casmi.models.ffm, depth 2, energy-conditioned) at a few collision energies, written as an
extra library (SpectralLibrary layout) plus a training index = base index + simulated rows.

    python scripts/simulate_library.py --n 100000 --workers 4
    python scripts/build_struct_meta.py --index artifacts/train_sim/index.npz \\
        --extra-holdout artifacts/splits/pool_ik14.txt \\
        --out artifacts/train_sim/struct_meta_pool.parquet

Validation answers (and pool structures) are never simulated; their chemical relatives are
removed at training time by the usual family exclusion (struct_meta max_tan_val). Resumable:
one chunk file per --chunk structures under <out>/chunks.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.formula import M_PROTON
from casmi.models import featurize as F

_FFM = None
CE_CHOICES = (10.0, 20.0, 30.0, 40.0, 60.0)


def _init(proton: str, cleave: str) -> None:
    global _FFM
    from casmi.models.ffm import FactorisedForward
    from casmi.models.proton import CleavageProbScorer, ProtonScorer

    _FFM = FactorisedForward(ProtonScorer(proton), CleavageProbScorer(cleave))


def spectrum(masses, w, mass, mode, ce, top=64, floor=0.01):
    """Predicted neutral fragment masses + weights -> preprocessed (mz, it) like the library
    (charge carrier added, precursor ion kept with an energy-dependent survival, duplicates
    summed, top peaks, sqrt then max-normalised)."""
    sign = -1.0 if mode == "negative" else 1.0
    prec = mass + sign * M_PROTON
    mz = np.asarray(masses, float) + sign * M_PROTON
    w = np.asarray(w, float)
    keep = (mz > 40.0) & (mz < prec - 0.5) & (w > 0)
    mz, w = mz[keep], w[keep]
    surv = np.exp(-ce / 20.0) * (w.max() if len(w) else 1.0) * 2.0
    mz, w = np.append(mz, prec), np.append(w, max(surv, 1e-3))
    key = np.round(mz, 3)
    u, inv = np.unique(key, return_inverse=True)
    ws = np.zeros(len(u))
    np.add.at(ws, inv, w)
    ws = ws / ws.max()
    sel = ws >= floor
    u, ws = u[sel], ws[sel]
    if len(u) > top:
        o = np.argsort(-ws)[:top]
        u, ws = u[o], ws[o]
    o = np.argsort(u)
    it = np.sqrt(ws[o])
    return u[o].astype(np.float32), (it / it.max()).astype(np.float32), float(prec)


def _work(job):
    smiles, mass, mode, ces = job
    out = []
    for ce in ces:
        try:
            m, w = _FFM.predict(smiles, mode, ce, depth=2)
        except Exception:
            m, w = np.zeros(0), np.zeros(0)
        if len(m) == 0 or not np.isfinite(w).all() or w.max() <= 0:
            continue
        out.append((ce, *spectrum(m, w, mass, mode, ce)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--base-index", default="artifacts/train/index.npz")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--library-extra", nargs="*", default=[], help="extras between main and sim")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--holdout-ik14", nargs="*", default=["artifacts/splits/pool_ik14.txt"])
    ap.add_argument("--proton-model", default="artifacts/models/proton_v1")
    ap.add_argument("--cleave-model", default="artifacts/models/cleave_v1")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-ce", type=int, default=3, help="energies per structure")
    ap.add_argument("--neg-frac", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-lib", default="artifacts/library_sim")
    ap.add_argument("--out-index", default="artifacts/train_sim")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    db = pq.read_table(
        args.db, columns=["ik14", "smiles", "mass", "in_coconut", "in_train"]
    ).to_pandas()
    hold = set(pd.read_parquet(Path(args.split_dir) / "structures.parquet").ik14)
    for f in args.holdout_ik14:
        if Path(f).exists():
            hold |= set(Path(f).read_text().split())
    elig = np.flatnonzero(
        db.in_coconut.to_numpy()
        & ~db.in_train.to_numpy()
        & (db.mass.to_numpy() >= 150)
        & (db.mass.to_numpy() <= 1200)
        & ~db.ik14.isin(hold).to_numpy()
    )
    pick = np.sort(rng.choice(elig, size=min(args.n, len(elig)), replace=False))
    modes = np.where(rng.random(len(pick)) < args.neg_frac, "negative", "positive")
    ces = [rng.choice(CE_CHOICES, size=args.n_ce, replace=False) for _ in pick]
    print(f"{len(elig):,} eligible COCONUT structures, simulating {len(pick):,}", flush=True)

    lib_dir = Path(args.out_lib)
    chunks = lib_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers, _init, (args.proton_model, args.cleave_model)) as pool:
        for c0 in range(0, len(pick), args.chunk):
            f = chunks / f"{c0:07d}.npz"
            if f.exists():
                continue
            sl = slice(c0, c0 + args.chunk)
            jobs = [
                (db.smiles.iat[r], float(db.mass.iat[r]), m, [float(x) for x in c])
                for r, m, c in zip(pick[sl], modes[sl], ces[sl], strict=True)
            ]
            res = pool.map(_work, jobs, chunksize=50)
            rows, mzs, its = [], [], []
            for r, m, spectra in zip(pick[sl], modes[sl], res, strict=True):
                for ce, mz, it, prec in spectra:
                    rows.append((r, m == "negative", ce, prec, len(mz)))
                    mzs.append(mz)
                    its.append(it)
            a = np.array(rows, np.float64).reshape(-1, 5)
            np.savez(
                f,
                meta=a,
                mz=np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
                it=np.concatenate(its) if its else np.zeros(0, np.float32),
            )
            print(f"  {c0 + args.chunk:,} structures, {time.time() - t0:.0f}s", flush=True)

    parts = [np.load(f) for f in sorted(chunks.glob("*.npz"))]
    meta_a = np.concatenate([p["meta"] for p in parts])
    mz = np.concatenate([p["mz"] for p in parts]).astype(np.float32)
    it = np.concatenate([p["it"] for p in parts]).astype(np.float32)
    r = meta_a[:, 0].astype(np.int64)
    neg = meta_a[:, 1] > 0
    n = meta_a[:, 4].astype(np.int64)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    meta = pd.DataFrame(
        {
            "ik14": db.ik14.to_numpy()[r],
            "mass": db.mass.to_numpy()[r],
            "adduct": np.where(neg, "[M-H]-", "[M+H]+"),
            "ionization_mode": np.where(neg, "negative", "positive"),
            "precursor_mz": meta_a[:, 3],
            "ingest_lib": "sim_ffm",
            "start": start,
            "n": n,
            "in_train": False,
            "ce_ev": meta_a[:, 2],
        }
    )
    np.savez(lib_dir / "peaks.npz", mz=mz, intensity=it)
    meta.to_parquet(lib_dir / "meta.parquet", index=False)
    u = np.unique(r)
    pd.DataFrame(
        {"ik14": db.ik14.to_numpy()[u], "smiles": db.smiles.to_numpy()[u], "std_ik14": ""}
    ).to_parquet(lib_dir / "structures.parquet", index=False)
    cfg = json.loads((Path(args.library) / "config.json").read_text())
    cfg["simulated"] = {k: v for k, v in vars(args).items() if k not in ("db",)}
    (lib_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # training index: base rows + simulated rows (offset past the main + extra libraries)
    base = dict(np.load(args.base_index))
    offset = sum(
        len(pd.read_parquet(Path(x) / "meta.parquet", columns=["n"]))
        for x in (args.library, *args.library_extra)
    )
    k = len(meta)
    other = F.INSTRUMENTS.index("other")
    idx = {
        "rows": np.concatenate([base["rows"], offset + np.arange(k)]),
        "struct": np.concatenate([base["struct"], r]),
        "ce": np.concatenate([base["ce"], meta_a[:, 2].astype(np.float32)]),
        "instrument": np.concatenate([base["instrument"], np.full(k, other, np.int8)]),
        "is_e180": np.concatenate([base["is_e180"], np.zeros(k, bool)]),
        "is_timstof": np.concatenate([base["is_timstof"], np.zeros(k, bool)]),
        "win_lo": base["win_lo"],
        "win_hi": base["win_hi"],
    }
    oi = Path(args.out_index)
    oi.mkdir(parents=True, exist_ok=True)
    np.savez(oi / "index.npz", **idx)
    info = json.loads((Path(args.base_index).parent / "info.json").read_text())
    info |= {
        "spectra": int(len(idx["rows"])),
        "structures": int(len(np.unique(idx["struct"]))),
        "sim_spectra": int(k),
        "sim_structures": int(len(u)),
        "library_extra": [*args.library_extra, args.out_lib],
    }
    (oi / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

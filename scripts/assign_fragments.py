"""Assign peaks of training spectra to in-silico fragments of their known structure.

    python scripts/assign_fragments.py --per-structure 6 --workers 6 --out artifacts/fragments
    python scripts/assign_fragments.py --max-heavy 15 --adducts "[M+H]+" "[M-H]-" \
        --out artifacts/fragments_small          # small dev set (minutes)

Training data for the fragment-propensity GNN (pairwise peak-area ratios). Only structures of
training rows (split 0, not junk) are used, so the validation splits stay clean. For every
structure: enumerate fragments (casmi.fragment, depth 2), then for up to ``--per-structure``
of its preprocessed library spectra assign every explainable peak to its simplest fragment.

Output (parquet):
  structures.parquet   ik14, smiles, n_heavy, n_fragments
  fragments.parquet    ik14, frag_id, depth, mass, partner, atoms (list<int16>)   [referenced only]
  assignments/*.parquet  ik14, row, peak_idx, mz, intensity, frag_id, depth, n_alt (fragments
                         explaining the peak at that depth; 1 = unambiguous), h_shift, ion
                         (0 = [f±H], 1 = adduct cation), adduct, mode, precursor_mz
                         (chunked; read the directory with pandas)
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import chem
from casmi.candidates.library import SpectralLibrary
from casmi.formula import M_H, M_PROTON, _ion_shifts
from casmi.fragment import FragmentConfig, FragmentScorer

_LIB: SpectralLibrary | None = None
_ROWS: pd.DataFrame | None = None
_SCORER: FragmentScorer | None = None


_SORTED: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _sorted_masses(fs: FragmentScorer, smiles: str):
    """Fragment masses with all H shifts, sorted, with their depth and fragment index."""
    if smiles not in _SORTED:
        if len(_SORTED) > 64:
            _SORTED.clear()
        fr = fs._frag(smiles)
        hs = np.arange(-fs.cfg.h_shift, fs.cfg.h_shift + 1) * M_H
        allm = (fr.masses[:, None] + hs[None, :]).ravel()
        order = np.argsort(allm)
        _SORTED[smiles] = (
            allm[order],
            np.repeat(fr.depth, len(hs))[order],
            np.repeat(np.arange(len(fr.masses)), len(hs))[order],
        )
    return _SORTED[smiles]


def _work(task: tuple[str, str, np.ndarray]):
    ik14, smiles, rows = task
    fs, lib = _SCORER, _LIB
    fr = fs._frag(smiles)
    if fr is None:
        return None
    cfg = fs.cfg
    recs, used = [], set()
    for r in rows:
        mz, it = lib.spectrum(int(r))
        p = float(_ROWS.precursor_mz.iat[r])
        add = str(_ROWS.adduct.iat[r])
        keep = mz < p - cfg.precursor_gap
        # include the intact-molecule peak (depth 0) when present: it is the survival reference
        intact = np.abs(mz - p) <= np.maximum(p * cfg.ppm * 1e-6, cfg.min_da)
        keep |= intact
        mz_k, it_k, pidx = mz[keep], it[keep], np.flatnonzero(keep)
        if len(mz_k) < 2:
            continue
        d, which = fs.explain(smiles, mz_k, p, add)
        ok = d >= 0
        if ok.sum() < 2:
            continue
        # ambiguity: number of distinct fragments at the same (minimal) depth that also explain
        # the peak, over all H shifts and ion types (1 = unambiguous)
        allm, alld, allk = _sorted_masses(fs, smiles)
        tol = np.maximum(mz_k * cfg.ppm * 1e-6, cfg.min_da)
        n_alt = np.zeros(len(mz_k), dtype=np.int64)
        for shift in _ion_shifts(add):
            neutral = mz_k - shift
            lo = np.searchsorted(allm, neutral - tol, side="left")
            hi = np.searchsorted(allm, neutral + tol, side="right")
            for i in np.flatnonzero(ok & (hi > lo)):
                sl = slice(lo[i], hi[i])
                ks = allk[sl][alld[sl] == d[i]]
                n_alt[i] = max(n_alt[i], len(np.unique(ks)))
        a = chem.parse_adduct(add)
        # ion families: 0 = protonated/deprotonated (radical ions are degenerate with it at
        # 15 ppm: one H differs from a proton by two electron masses), 1 = adduct cation kept
        ions = [(0, (1.0 if a.charge > 0 else -1.0) * M_PROTON)]
        if a.delta > 1.5:
            ions.append((1, a.offset))
        for i in np.flatnonzero(ok):
            best = None
            for fam, shift in ions:
                resid = mz_k[i] - shift - fr.masses[which[i]]
                h = int(np.rint(resid / M_H))
                err = abs(resid - h * M_H)
                if best is None or err < best[0]:
                    best = (err, h, fam)
            _, h, fam = best
            recs.append(
                (
                    ik14,
                    int(r),
                    int(pidx[i]),
                    float(mz_k[i]),
                    float(it_k[i]),
                    int(which[i]),
                    int(d[i]),
                    int(n_alt[i]),
                    h,
                    fam,
                    add,
                    str(_ROWS.ionization_mode.iat[r]),
                    p,
                )
            )
            used.add(int(which[i]))
    if not recs:
        return None
    frags = [
        (ik14, k, int(fr.depth[k]), float(fr.masses[k]), int(fr.partner[k]), sorted(fr.atoms[k]))
        for k in sorted(used)
    ]
    return (ik14, smiles, fr.n_heavy, len(fr.masses)), frags, recs


def main() -> None:
    global _LIB, _ROWS, _SCORER
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--per-structure", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="structures (0 = all)")
    ap.add_argument("--max-heavy", type=int, default=0, help="keep structures <= N heavy atoms")
    ap.add_argument("--adducts", nargs="*", default=None, help="keep only these adducts")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/fragments")
    args = ap.parse_args()

    t0 = time.time()
    _LIB = SpectralLibrary(args.library)
    meta = _LIB.meta
    assign = pd.read_parquet(Path(args.split_dir) / "row_assign.parquet")
    ok = (assign.split.to_numpy() == 0) & ~assign.junk.to_numpy()
    rows = meta[["ik14", "adduct", "ionization_mode", "precursor_mz"]].copy()
    smi = pd.read_parquet(Path(args.library) / "structures.parquet").drop_duplicates("ik14")
    smiles_of = dict(zip(smi.ik14, smi.smiles, strict=True))
    _ROWS = rows
    # each forked worker holds its own cache: keep it small (structures are processed once)
    _SCORER = FragmentScorer(FragmentConfig(max_depth=args.max_depth), cache_size=64)

    rng = np.random.default_rng(args.seed)
    if args.adducts:
        ok &= rows.adduct.isin(args.adducts).to_numpy()
    idx = np.flatnonzero(ok)
    groups = pd.Series(idx).groupby(rows.ik14.to_numpy()[idx])
    small: set[str] = set()
    if args.max_heavy:
        from rdkit import Chem

        for ik, smi in smiles_of.items():
            m = Chem.MolFromSmiles(smi)
            if m is not None and m.GetNumAtoms() <= args.max_heavy:
                small.add(ik)
        print(f"{len(small)} structures with <= {args.max_heavy} heavy atoms", flush=True)
    tasks = []
    for ik, g in groups:
        if ik not in smiles_of or (args.max_heavy and ik not in small):
            continue
        g = g.to_numpy()
        if len(g) > args.per_structure:
            g = rng.choice(g, args.per_structure, replace=False)
        tasks.append((ik, smiles_of[ik], np.sort(g)))
    if args.limit:
        tasks = [tasks[i] for i in sorted(rng.choice(len(tasks), args.limit, replace=False))]
    print(
        f"{len(tasks)} structures, {sum(len(t[2]) for t in tasks)} spectra;"
        f" loaded in {time.time() - t0:.0f}s",
        flush=True,
    )

    out = Path(args.out)
    (out / "assignments").mkdir(parents=True, exist_ok=True)
    cols = [
        "ik14",
        "row",
        "peak_idx",
        "mz",
        "intensity",
        "frag_id",
        "depth",
        "n_alt",
        "h_shift",
        "ion",
        "adduct",
        "mode",
        "precursor_mz",
    ]
    structs, frags, recs = [], [], []
    n_rec, n_spec, part = 0, set(), 0

    def flush():
        nonlocal recs, part
        if recs:
            pd.DataFrame(recs, columns=cols).to_parquet(
                out / "assignments" / f"part-{part:03d}.parquet", index=False
            )
            part += 1
            recs = []

    t1, done = time.time(), 0
    with mp.get_context("fork").Pool(args.workers) as pool:
        for res in pool.imap_unordered(_work, tasks, chunksize=16):
            done += 1
            if res is not None:
                s, f, r = res
                structs.append(s)
                frags.extend(f)
                recs.extend(r)
                n_rec += len(r)
                n_spec.update(x[1] for x in r)
                if len(recs) >= 2_000_000:
                    flush()
            if done % 5000 == 0:
                el = time.time() - t1
                eta = el / done * (len(tasks) - done)
                print(
                    f"  {done}/{len(tasks)} structures, {el:.0f}s, ETA {eta:.0f}s,"
                    f" {n_rec} assignments",
                    flush=True,
                )

    flush()
    pd.DataFrame(structs, columns=["ik14", "smiles", "n_heavy", "n_fragments"]).to_parquet(
        out / "structures.parquet", index=False
    )
    pd.DataFrame(
        frags, columns=["ik14", "frag_id", "depth", "mass", "partner", "atoms"]
    ).to_parquet(out / "fragments.parquet", index=False)
    print(
        f"{len(structs)} structures, {len(frags)} fragments, {n_rec} assigned peaks in"
        f" {len(n_spec)} spectra ({n_rec / max(1, len(n_spec)):.1f} per spectrum) -> {out}"
        f" ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()

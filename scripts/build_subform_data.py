"""Training data for the substructure model: annotated peaks + per-peak fragment labels.

    python scripts/build_subform_data.py --max-spectra 750000 --out artifacts/subform

Family-honest training spectra (structures within 0.70 Tanimoto of a validation / fusion-pool
answer excluded, as in build_proton_labels.py), up to ``--per-struct`` per structure. Per
spectrum, the top ``--max-peaks`` peaks below the precursor, each annotated with the true
formula (casmi.annotate: fragment and neutral-loss element counts, ion type, ppm, ambiguity)
and, where a depth-1 bridge cleavage of the true structure explains it (+-2 H), the Morgan
fingerprints of the charged fragment and of the neutral complement.

Molecule-level targets are not stored: they are ``artifacts/db/fp_morgan2_2048.npy[struct]``.
Written in chunks (``part_XXXX.npz``); a rerun skips finished chunks (resumable).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import annotate
from casmi.candidates.library import SpectralLibrary
from casmi.formula import M_H, M_PROTON
from casmi.models.ffm import fragment_pairs
from casmi.models.proton import frag_fingerprint

PPM, MIN_DA = 15.0, 0.003
_G: dict = {}


def _depth1(mz: np.ndarray, pairs, sign: float):
    """Per peak: (index into pairs, side 0 = a / 1 = b, |error|) of the closest charged depth-1
    fragment, or -1."""
    best = np.full(len(mz), -1, np.int64)
    side = np.zeros(len(mz), np.int8)
    err = np.full(len(mz), np.inf)
    if not pairs:
        return best, side
    m = np.array([[p[3], p[4]] for p in pairs])  # (n_pairs, 2)
    tol = np.maximum(mz * PPM * 1e-6, MIN_DA)
    for h in range(-2, 3):
        t = m + sign * M_PROTON + h * M_H
        d = np.abs(mz[:, None, None] - t[None])  # (P, n_pairs, 2)
        flat = d.reshape(len(mz), -1)
        j = flat.argmin(1)
        e = flat[np.arange(len(mz)), j] + 1e-4 * abs(h)  # prefer fewer rearranged H on ties
        upd = (e < err) & (flat[np.arange(len(mz)), j] <= tol)
        best[upd], side[upd], err[upd] = j[upd] // 2, (j[upd] % 2).astype(np.int8), e[upd]
    return best, side


def build_chunk(args):
    k, rows, out_dir, max_peaks, frag_bits = args
    path = Path(out_dir) / f"part_{k:04d}.npz"
    if path.exists():
        return k, 0
    lib, rc, struct_of = _G["lib"], _G["rc"], _G["struct_of"]
    s, n_el = len(rows), len(annotate.ELEMENTS)
    a_mz = np.zeros((s, max_peaks), np.float32)
    a_it = np.zeros((s, max_peaks), np.float16)
    a_ok = np.zeros((s, max_peaks), bool)
    a_cnt = np.zeros((s, max_peaks, n_el), np.uint8)
    a_loss = np.zeros((s, max_peaks, n_el), np.uint8)
    a_ion = np.full((s, max_peaks), -1, np.int8)
    a_ppm = np.zeros((s, max_peaks), np.float16)
    a_alt = np.zeros((s, max_peaks), np.uint8)
    a_frag = np.full((s, max_peaks), -1, np.int32)
    frag_fps, frag_key = [], {}
    pair_cache: dict = {}
    for i, r in enumerate(rows):
        smi, add, pmz, mode, f = rc[r]
        if not isinstance(f, str):
            continue
        mz, it = lib.spectrum(r)
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        keep = mz < pmz - 0.5
        mz, it = mz[keep], it[keep]
        if len(mz) > max_peaks:
            sel = np.sort(np.argpartition(-it, max_peaks - 1)[:max_peaks])
            mz, it = mz[sel], it[sel]
        p = len(mz)
        if p == 0:
            continue
        a = annotate.annotate(f, mz, pmz, add)
        a_mz[i, :p], a_it[i, :p], a_ok[i, :p] = mz, it, a.ok
        a_cnt[i, :p] = np.clip(a.counts, 0, 255)
        a_loss[i, :p] = np.clip(a.loss, 0, 255)
        a_ion[i, :p], a_ppm[i, :p], a_alt[i, :p] = a.ion, a.ppm, np.clip(a.n_alt, 0, 255)
        if smi not in pair_cache:
            pair_cache[smi] = fragment_pairs(smi)
        pairs = pair_cache[smi]
        bi, side = _depth1(mz, pairs, 1.0 if mode == "positive" else -1.0)
        for j in np.flatnonzero(bi >= 0):
            pr = pairs[bi[j]]
            charged, neutral = (pr[5], pr[6]) if side[j] == 0 else (pr[6], pr[5])
            key = (charged, neutral)
            if key not in frag_key:
                frag_key[key] = len(frag_fps)
                frag_fps.append(
                    np.concatenate(
                        [
                            np.packbits(frag_fingerprint(charged, frag_bits)),
                            np.packbits(frag_fingerprint(neutral, frag_bits)),
                        ]
                    )
                )
            a_frag[i, j] = frag_key[key]
    fp = np.stack(frag_fps) if frag_fps else np.zeros((0, frag_bits // 4), np.uint8)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        row=rows,
        struct=struct_of[rows],
        mz=a_mz,
        it=a_it,
        ok=a_ok,
        counts=a_cnt,
        loss=a_loss,
        ion=a_ion,
        ppm=a_ppm,
        n_alt=a_alt,
        frag=a_frag,
        frag_fp=fp,  # (F, 2 * frag_bits / 8): charged fragment bits, then neutral complement
    )
    tmp.rename(path)
    return k, s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-spectra", type=int, default=750_000)
    ap.add_argument("--per-struct", type=int, default=3)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--frag-bits", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=10_000)
    ap.add_argument("--exclude-val-sim", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/subform")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load("artifacts/train/index.npz")
    rows, struct = z["rows"], z["struct"]
    sm = pd.read_parquet("artifacts/train/struct_meta_pool.parquet").set_index("db_row")
    near = sm.max_tan_val.reindex(struct).to_numpy(float) >= args.exclude_val_sim
    keep = ~np.nan_to_num(near, nan=False).astype(bool)
    rows, struct = rows[keep], struct[keep]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(rows))
    rows, struct = rows[perm], struct[perm]
    pick = pd.Series(np.arange(len(rows))).groupby(struct).head(args.per_struct).to_numpy()
    pick = np.sort(pick[: args.max_spectra])  # random order, deterministic given the seed
    rows, struct = rows[pick], struct[pick]
    struct_of = np.full(int(z["rows"].max()) + 1, -1, np.int64)
    struct_of[rows] = struct
    cols = ["normalized_smiles", "adduct", "precursor_mz", "ionization_mode", "formula"]
    rcd = pd.read_parquet("artifacts/rows_cache.parquet", columns=cols)
    rc = {int(r): t for r, t in zip(rows, rcd.iloc[rows].itertuples(index=False), strict=True)}
    del rcd
    _G.update(lib=SpectralLibrary("artifacts/library"), rc=rc, struct_of=struct_of)
    chunks = [rows[i : i + args.chunk] for i in range(0, len(rows), args.chunk)]
    (out / "info.json").write_text(
        json.dumps(
            {
                **vars(args),
                "n_spectra": int(len(rows)),
                "n_struct": int(len(np.unique(struct))),
                "n_chunks": len(chunks),
            },
            indent=1,
        )
    )
    print(
        f"{len(rows):,} spectra of {len(np.unique(struct)):,} structures, {len(chunks)} chunks"
        f" ({time.time() - t0:.0f}s)",
        flush=True,
    )
    jobs = [(k, c, str(out), args.max_peaks, args.frag_bits) for k, c in enumerate(chunks)]
    done = 0
    with Pool(args.workers) as pool:
        for k, n in pool.imap_unordered(build_chunk, jobs):
            done += 1
            print(
                f"[{time.strftime('%H:%M')}] chunk {k} ({n:,}) {done}/{len(chunks)}"
                f" {time.time() - t0:.0f}s",
                flush=True,
            )
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

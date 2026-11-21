"""Peak-isomer sub-challenge, data: every clean peak of the training spectra with the H-shift
neighbourhood of the piece that explains it (casmi.fragtable.clean_clusters).

Sub-challenge (user, 2026-11-21): given a clean peak and its -3..+3 H neighbours, which of the
same-formula pieces produced it? Labels: the piece identity; alternatives: other identities with
the same formula (scripts/peak_isomer_bench.py). Same spectrum selection as
scripts/build_fragment_table.py (no Na/K, no validation structures, <= 4 spectra per structure
and polarity).

Output: artifacts/peakiso/clusters/part_*.parquet, one row per (spectrum, identity):
  ik14, row, pol, ebin, depth, n_heavy, ident, formula, k, v_m3..v_p3, iso1, iso2, contam, rel

  python scripts/build_peak_clusters.py --structures 20000 --workers 3
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import build_fragment_table as bft
import numpy as np
import pandas as pd
from build_fragment_table import KN, e_bin, init, select_jobs  # noqa: E402 (scripts/ on path)

from casmi.bondtable import energy_per_dof
from casmi.candidates.library import SpectralLibrary
from casmi.fragtable import clean_clusters, identities, piece_formula


def one_structure(job):
    ik14, smiles, spectra = job
    t = bft._SC.table(smiles)
    if t is None or not len(t.mass):
        return ik14, None
    names, lid = np.unique(identities(t), return_inverse=True)
    first = np.unique(lid, return_index=True)[1]
    depth = np.full(len(names), 99)
    np.minimum.at(depth, lid, t.depth)
    formula = [piece_formula(t.mol, t.fr.atoms[t.keep[f]]) for f in first]
    heavy = [len(t.fr.atoms[t.keep[f]]) for f in first]
    rows = []
    for row, mz, it, positive, prec, ce in spectra:
        sign, pol = (1.0, "+") if positive else (-1.0, "-")
        b = e_bin(energy_per_dof(ce, prec, t.n_all))
        for c in clean_clusters(t.mass, lid, mz, np.asarray(it, float) ** 2, sign, prec):
            rows.append(
                (ik14, row, pol, b, int(depth[c.lid]), heavy[c.lid], names[c.lid])
                + (formula[c.lid], c.k, *c.v, *c.iso, c.contam, c.rel)
            )
    cols = ["ik14", "row", "pol", "ebin", "depth", "n_heavy", "ident", "formula", "k"]
    cols += [f"v_{k}" for k in KN] + ["iso1", "iso2", "contam", "rel"]
    return ik14, (pd.DataFrame(rows, columns=cols) if rows else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="artifacts/cleave/labels_all.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--structures", type=int, default=20000)
    ap.add_argument("--per-structure", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="artifacts/peakiso/clusters")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = select_jobs(a.labels, a.structures, a.per_structure, a.seed)
    done = {x for f in out.glob("done_*.txt") for x in f.read_text().split()}
    t = t[~t.ik14.isin(done)]
    print(f"{t.ik14.nunique()} structures, {len(t)} spectra to do ({len(done)} done)", flush=True)
    lib = SpectralLibrary("artifacts/library")

    def jobs():
        for ik, g in t.groupby("ik14", sort=False):
            sp = []
            for r, mode, ce, prec in zip(g.row, g["mode"], g.ce, g.max_mz, strict=True):
                mz, it = lib.spectrum(r)
                sp.append(
                    (int(r), np.array(mz, float), np.array(it, float), mode == "positive", prec, ce)
                )
            yield ik, g.smiles.iloc[0], sp

    n0 = len(list(out.glob("done_*.txt")))
    frames, fin, t0 = [], [], time.time()

    def flush(n):
        if frames:
            pd.concat(frames).to_parquet(out / f"part_{n:05d}.parquet")
        (out / f"done_{n:05d}.txt").write_text("\n".join(fin))

    with Pool(a.workers, initializer=init, initargs=(a.phys,)) as pool:
        for i, (ik, d) in enumerate(pool.imap_unordered(one_structure, jobs(), 4), 1):
            fin.append(ik)
            if d is not None:
                frames.append(d)
            if i % a.chunk == 0:
                flush(n0 + i // a.chunk)
                frames, fin = [], []
                print(f"  {i} structures, {time.time() - t0:.0f} s", flush=True)
    flush(n0 + 10**4)
    n = sum(len(pd.read_parquet(f, columns=["k"])) for f in out.glob("part_*.parquet"))
    print(f"done: {n} clean clusters, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

"""Per-molecule fragment events for the parent-aware appearance model (user, 2026-11-21: a GNN
over the whole molecule with a slot marking the query fragment; readout = probability to see it).

The fragment table pooled each piece over its molecules; this keeps the parent, the spectrum and
its energy. Per training structure (same selection as scripts/build_fragment_table.py: no
validation structures, no Na/K adducts, <= 4 spectra per structure and polarity) and spectrum,
every piece of the molecule is classified with casmi.fragtable.observe:

  y = 1        clean peak (only this piece explains it)
  y = 1 / c    seen only in shared peaks, c = fewest contenders over its shared peaks (a soft
               split of the credit)
  y = 0        no peak at any of its ions
  (isotope-only pieces are left out)

All pieces with y > 0 are kept; negatives are sampled at --neg per positive (at least --min-neg
per spectrum) and carry weight = (negatives in the spectrum) / (negatives kept), so weighted
rates stay unbiased.

Output: artifacts/fragevents/
  molecules.parquet       ik14, smiles
  events/part_*.parquet   ik14, row, pol, x (energy per mode, NaN unknown), depth, atoms (fragment
                          heavy-atom indices, ","-joined), ident, w_share (bond-model share of the
                          in-range weight), y, weight, share (observed intensity share
                          of the spectrum at the piece's ions: clean peaks fully, shared
                          peaks split equally among their contenders), comb_m3..comb_p3
                          (pieces with a clean peak: intensity shares at their H shifts -3..3,
                          casmi.fragtable.clean_clusters; NaN otherwise)

  python scripts/build_fragment_events.py --structures 30000 --workers 3
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import build_fragment_table as bft
import numpy as np
import pandas as pd
from build_fragment_table import init, select_jobs  # noqa: E402 (scripts/ on path)

from casmi.bondtable import energy_per_dof
from casmi.candidates.library import SpectralLibrary
from casmi.fragtable import clean_clusters, identities, observe
from casmi.io import low_precision


def one_structure(job):
    ik14, smiles, spectra, neg, min_neg, seed = job
    t = bft._SC.table(smiles)
    if t is None or not len(t.mass):
        return ik14, None
    names, lid = np.unique(identities(t), return_inverse=True)
    first = np.unique(lid, return_index=True)[1]
    depth = np.full(len(names), 99)
    np.minimum.at(depth, lid, t.depth)
    atoms = [",".join(map(str, sorted(t.fr.atoms[t.keep[f]]))) for f in first]
    rng = np.random.default_rng(seed)
    rows = []
    for row, mz, it, positive, prec, ce in spectra:
        if low_precision(mz):  # excluded (decision 2026-11-21)
            continue
        sign, pol = (1.0, "+") if positive else (-1.0, "-")
        x = energy_per_dof(ce, prec, t.n_all)
        w = bft._SC.weights(t, smiles, x, sign, ce)
        ob = observe(t.mass, lid, w, mz, np.asarray(it, float) ** 2, sign, prec)
        # comb targets: for pieces with a clean peak, the intensities at their 7 H shifts
        combs = {
            c.lid: c.v / c.v.sum()
            for c in clean_clusters(t.mass, lid, mz, np.asarray(it, float) ** 2, sign, prec)
            if c.v.sum() > 0
        }
        if ob is None:
            continue
        y = np.where(ob.status == 1, 1.0, 0.0)
        contenders: dict[tuple, set] = {}
        for p, _, loc, _, _ in ob.shared:
            contenders.setdefault(p, set()).add(loc)
        fewest: dict[int, int] = {}
        for locs in contenders.values():
            for loc in locs:
                fewest[loc] = min(fewest.get(loc, 10**9), len(locs))
        pos_of = {int(i): k for k, i in enumerate(ob.ids)}
        for loc, c in fewest.items():
            k = pos_of[loc]
            if ob.status[k] == 2:
                y[k] = 1.0 / c
        # observed intensity share: clean peaks fully, shared peaks split among contenders
        share = ob.int_clean.copy()
        peak_share = {}
        for pk, sh, _, _, _ in ob.shared:
            peak_share[pk] = sh
        for pk, locs in contenders.items():  # each distinct contender gets an equal part
            for loc in locs:
                share[pos_of[loc]] += peak_share[pk] / len(locs)
        keep_pos = np.flatnonzero(y > 0)
        negs = np.flatnonzero(ob.status == 0)
        n_keep = min(len(negs), max(min_neg, neg * len(keep_pos)))
        keep_neg = rng.choice(negs, n_keep, replace=False) if n_keep else np.zeros(0, int)
        wneg = len(negs) / max(n_keep, 1)
        for k, wt in [(k, 1.0) for k in keep_pos] + [(k, wneg) for k in keep_neg]:
            j = int(ob.ids[k])
            comb = combs.get(j, np.full(7, np.nan))
            rows.append(
                (ik14, row, pol, x, int(depth[j]), atoms[j], names[j], ob.w_share[k], y[k], wt)
                + (float(share[k]),)
                + tuple(float(v) for v in comb)
            )
    if not rows:
        return ik14, None
    cols = ["ik14", "row", "pol", "x", "depth", "atoms", "ident", "w_share", "y", "weight"]
    kcols = [f"comb_{k}" for k in ("m3", "m2", "m1", "0", "p1", "p2", "p3")]
    return ik14, pd.DataFrame(rows, columns=[*cols, "share", *kcols])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="artifacts/cleave/labels_all.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--structures", type=int, default=30000)
    ap.add_argument("--per-structure", type=int, default=4)
    ap.add_argument("--neg", type=int, default=10, help="negatives kept per positive")
    ap.add_argument("--min-neg", type=int, default=50, help="negatives kept per spectrum at least")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="artifacts/fragevents")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "events").mkdir(parents=True, exist_ok=True)
    t = select_jobs(a.labels, a.structures, a.per_structure, a.seed)
    mol = t.drop_duplicates("ik14")[["ik14", "smiles"]]
    mol.to_parquet(out / "molecules.parquet")
    done = {x for f in (out / "events").glob("done_*.txt") for x in f.read_text().split()}
    t = t[~t.ik14.isin(done)]
    print(f"{t.ik14.nunique()} structures, {len(t)} spectra to do ({len(done)} done)", flush=True)
    lib = SpectralLibrary("artifacts/library")

    def jobs():
        for n, (ik, g) in enumerate(t.groupby("ik14", sort=False)):
            sp = []
            for r, mode, ce, prec in zip(g.row, g["mode"], g.ce, g.max_mz, strict=True):
                mz, it = lib.spectrum(r)
                sp.append(
                    (int(r), np.array(mz, float), np.array(it, float), mode == "positive", prec, ce)
                )
            yield ik, g.smiles.iloc[0], sp, a.neg, a.min_neg, a.seed * 10**6 + n

    n0 = len(list((out / "events").glob("done_*.txt")))
    frames, fin, t0 = [], [], time.time()

    def flush(n):
        if frames:
            pd.concat(frames).to_parquet(out / "events" / f"part_{n:05d}.parquet")
        (out / "events" / f"done_{n:05d}.txt").write_text("\n".join(fin))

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
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

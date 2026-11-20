"""Count bond-cleavage observations in training spectra -> artifacts/cleave/bond_table.parquet.

Spectra: the family-honest training rows of artifacts/cleave/labels_all.parquet (structures
within Tanimoto 0.70 of a validation / pool answer already excluded), a random sample of
--spectra. Per spectrum, every single-cleavage event of its structure (bridge bond, or a ring
opened by two bonds of the same ring, into exactly two pieces) is "observed" when an ion of
either piece ([m +- H]+/- with -2..+1 H, 10 ppm / 3 mDa) matches a peak >= 1 % of the base
peak; events whose pieces are both outside 50 .. precursor - 0.5 are skipped (unobservable).
Counts per (kind, level, key) as in casmi.bondtable.

    python scripts/build_bond_table.py --spectra 200000 --workers 6
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from casmi import chem
from casmi.bondtable import LEVELS, bond_keys, energy_per_dof, x_bin
from casmi.candidates.library import SpectralLibrary
from casmi.formula import M_H, M_PROTON
from casmi.fragment import _components

RDLogger.DisableLog("rdApp.*")
KS = np.arange(-2, 2) * M_H


def events(mol: Chem.Mol):
    """[(kind, bond indices, atoms of piece A, atoms of piece B)] of all single cleavages."""
    n = mol.GetNumAtoms()
    adj = {i: set() for i in range(n)}
    bonds = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].add(v)
        adj[v].add(u)
        bonds.append((min(u, v), max(u, v)))
    whole = frozenset(range(n))
    out = []
    for i, b in enumerate(mol.GetBonds()):
        if not b.IsInRing():
            c = _components(whole, adj, {bonds[i]})
            if len(c) == 2:
                out.append(("bridge", (i,), c[0], c[1]))
    seen = set()
    for ring in mol.GetRingInfo().BondRings():
        r = sorted(ring)
        for x in range(len(r)):
            for y in range(x + 1, len(r)):
                pr = (r[x], r[y])
                if pr in seen:
                    continue
                seen.add(pr)
                c = _components(whole, adj, {bonds[r[x]], bonds[r[y]]})
                if len(c) == 2:
                    out.append(("ring", pr, c[0], c[1]))
    return out


def observe(job):
    """(mol, x bin, [(kind, bond indices, observed)]) for one spectrum, or None."""
    mz, it, smiles, positive, prec, ce = job
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() > 80 or not len(mz):
        return None
    it = it**2  # library stores sqrt
    n_all = mol.GetNumAtoms() + sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    eb = x_bin(energy_per_dof(ce, prec, n_all))
    keep = (mz < prec - 0.5) & (it >= 0.01 * it.max())
    mz = np.sort(mz[keep])
    am = np.array(
        [chem.element_mass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()]
    )
    sign = 1.0 if positive else -1.0
    out = []
    for kind, bidx, a, b in events(mol):
        masses = [am[list(a)].sum(), am[list(b)].sum()]
        if all(m < 50 or m > prec - 0.5 for m in masses):
            continue
        ions = np.array([m + sign * M_PROTON + KS for m in masses]).ravel()
        tol = np.maximum(ions * 10e-6, 0.003)
        hit = bool(
            (np.searchsorted(mz, ions + tol, side="right") > np.searchsorted(mz, ions - tol)).any()
        )
        out.append((kind, bidx, hit))
    return mol, eb, out


def count_one(job):
    r = observe(job)
    cnt = Counter()
    if r is None:
        return cnt
    mol, eb, obs = r
    keys = bond_keys(mol)
    for kind, bidx, hit in obs:
        for bi in bidx:
            for lv, key in zip(LEVELS, keys[bi], strict=True):
                cnt[(kind, lv, key, eb, 0)] += 1
                cnt[(kind, lv, key, eb, 1)] += hit
    return cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="artifacts/cleave/bond_table.parquet")
    args = ap.parse_args()
    t = pq.read_table(
        "artifacts/cleave/labels_all.parquet", columns=["row", "smiles", "mode", "max_mz", "ce"]
    ).to_pandas()
    t = t.drop_duplicates("row")
    t = t.sample(min(args.spectra, len(t)), random_state=0)
    print(f"{len(t)} spectra, {t.smiles.nunique()} structures", flush=True)
    lib = SpectralLibrary("artifacts/library")
    jobs = []
    pos_ = t["mode"] == "positive"
    for r, smi, pos, prec, ce in zip(t.row, t.smiles, pos_, t.max_mz, t.ce, strict=True):
        mz, it = lib.spectrum(r)
        jobs.append((np.array(mz, float), np.array(it, float), smi, pos, prec, ce))
    del lib
    tot, t0 = Counter(), time.time()
    with Pool(args.workers) as pool:
        for i, c in enumerate(pool.imap_unordered(count_one, jobs, chunksize=64), 1):
            tot.update(c)
            if i % 10000 == 0:
                print(f"  {i} spectra, {len(tot) // 2} keys, {time.time() - t0:.0f}s", flush=True)
    rows = {}
    for (kind, lv, key, eb, j), v in tot.items():
        rows.setdefault((kind, lv, key, eb), [0, 0])[j] = v
    out = pd.DataFrame(
        [(k, lv, key, eb, n, h) for (k, lv, key, eb), (n, h) in rows.items()],
        columns=["kind", "level", "key", "x_bin", "n", "k"],
    )
    out.to_parquet(args.out, index=False)
    print(
        out[out.level == "L0"]
        .groupby(["kind", "x_bin"])[["n", "k"]]
        .sum()
        .assign(rate=lambda d: (d.k / d.n).round(3))
        .to_string()
    )
    pooled = out.groupby(["kind", "level", "key"], as_index=False)[["n", "k"]].sum()
    for kind, g in pooled[pooled.level == "L0"].groupby("kind"):
        g = g.assign(rate=g.k / g.n).sort_values("n", ascending=False)
        print(f"\n{kind}: {g.n.sum()} events, observed {g.k.sum() / g.n.sum():.2f}")
        print(g.head(15).round(3).to_string(index=False))
    print(pooled.groupby(["kind", "level"]).size().to_string())


if __name__ == "__main__":
    main()

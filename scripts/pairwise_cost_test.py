"""Pairwise explanation-cost test (10 Dec, user idea: expensive pairwise discrimination on the
shortlist). For Tally-L4's top rival vs the truth (build/frag_indistinguishable_p0.parquet, all
peaks), each peak gets each candidate's cheapest explanation:

  fragments   casmi.fragment.enumerate_fragments, up to --depth cuts (atom subsets)
  cost        -sum log p_b over the bonds the fragment cuts (fitted bond barriers at the default
              energy; ring bonds sqrt as in BarrierTable.bond_p) + h_pen * |k| for an H shift k
  peak        min cost over fragments whose neutral mass + k H matches (20 ppm, >= 3 mDa),
              k in -3..+3; unexplained -> cap
  pair score  sum over peaks of w * (cost_rival - cost_truth), w = intensity share or 1 (count);
              > 0 = the truth explains the spectrum more cheaply

Reported: share of queries where the truth is cheaper, for Tally's wins, losses, tied losses.

    python scripts/pairwise_cost_test.py --depth 3
"""

from __future__ import annotations

import argparse
import signal
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, "scripts")
from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.fragment import FragmentConfig, enumerate_fragments  # noqa: E402
from casmi.sheets import M_H_ATOM, X_DEFAULT  # noqa: E402

RDLogger.DisableLog("rdApp.*")


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout()


def frag_costs(mol, bar, depth, timeout):
    """(masses with own H, costs) of all fragments up to ``depth`` cuts, or None."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        fr = enumerate_fragments(mol, FragmentConfig(max_depth=depth, max_fragments=20000))
    except Timeout:
        return None
    finally:
        signal.alarm(0)
    if fr is None:
        return None
    bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()], np.int64)
    lp = np.log(np.clip(bar.bond_p(mol, X_DEFAULT), 1e-4, 1 - 1e-4)) if len(bonds) else np.zeros(0)
    n = mol.GetNumAtoms()
    mem = np.zeros((len(fr.atoms), n), bool)
    for i, at in enumerate(fr.atoms):
        mem[i, list(at)] = True
    cut = (mem[:, bonds[:, 0]] ^ mem[:, bonds[:, 1]]).astype(float) if len(bonds) else np.zeros((len(fr.atoms), 0))
    cost = -(cut @ lp)
    return np.asarray(fr.masses, float), cost


def peak_costs(n, masses, cost, h_pen, cap):
    """(P,) cheapest explanation cost per neutral peak mass."""
    out = np.full(len(n), cap)
    order = np.argsort(masses)
    ms, cs = masses[order], cost[order]
    for k in range(-3, 4):
        tgt = ms + k * M_H_ATOM
        tol = np.maximum(n * 20e-6, 0.003)
        lo = np.searchsorted(tgt, n - tol, side="left")
        hi = np.searchsorted(tgt, n + tol, side="right")
        for j in range(len(n)):
            if hi[j] > lo[j]:
                out[j] = min(out[j], cs[lo[j]:hi[j]].min() + h_pen * abs(k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--h-pen", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_parquet("build/frag_indistinguishable_p0.parquet")
    if a.limit:
        d = d.sample(a.limit, random_state=0)
    d["group"] = np.where(~d.lost, "Tally wins", np.where((d.truth_only <= 0.02) & (d.rival_only <= 0.02),
                          "loss, mutual tie", np.where(d.truth_only <= 0.02, "loss, truth-only <= 2 %", "loss, fixable")))  # fmt: skip
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", sorted(set(d.truth) | set(d.rival)))]).to_pandas().itertuples(index=False))  # fmt: skip
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    cache, rows, skipped = {}, [], 0
    for i, r in enumerate(d.itertuples()):
        fc = {}
        for side, ik in (("t", r.truth), ("r", r.rival)):
            if ik not in cache:
                m = Chem.MolFromSmiles(smi.get(ik, ""))
                cache[ik] = frag_costs(m, bar, a.depth, a.timeout) if m is not None else None
            fc[side] = cache[ik]
        if fc["t"] is None or fc["r"] is None:
            skipped += 1
            continue
        sw, sc, nt, nr = 0.0, 0.0, 0, 0
        for row, ad in zip(qr.rows[r.qid], qr.adducts[r.qid], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(mz) == 0:
                continue
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            ct = peak_costs(n, *fc["t"], a.h_pen, a.cap)
            cr = peak_costs(n, *fc["r"], a.h_pen, a.cap)
            w = it / it.sum()
            sw += float((w * (cr - ct)).sum())
            sc += float(np.sign(cr - ct).sum())
            nt += int((ct < cr - 1e-9).sum())
            nr += int((cr < ct - 1e-9).sum())
        rows.append({"qid": r.qid, "split": r.split, "group": r.group, "score_int": sw, "score_count": sc,
                     "peaks_truth_cheaper": nt, "peaks_rival_cheaper": nr})  # fmt: skip
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(d)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(f"build/pairwise_cost_d{a.depth}{'_n' + str(a.limit) if a.limit else ''}.parquet")
    print(f"\ndepth {a.depth}, H penalty {a.h_pen}, cap {a.cap}; queries {len(R)} (skipped {skipped}: enumeration failed or timed out)")
    print("share of queries where the truth explains the spectrum more cheaply than Tally's top rival (> 50 % = signal):")
    g = R.groupby("group").agg(n=("qid", "size"), by_intensity=("score_int", lambda x: (x > 0).mean()),
                               by_peak_count=("score_count", lambda x: (x > 0).mean()),
                               peaks_truth_cheaper=("peaks_truth_cheaper", "mean"), peaks_rival_cheaper=("peaks_rival_cheaper", "mean"))  # fmt: skip
    print(g.round(3).to_string())
    print("\nby split (all losses):")
    L = R[R.group != "Tally wins"]
    print(L.groupby("split").agg(n=("qid", "size"), by_intensity=("score_int", lambda x: (x > 0).mean()),
                                 by_peak_count=("score_count", lambda x: (x > 0).mean())).round(3).to_string())  # fmt: skip
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

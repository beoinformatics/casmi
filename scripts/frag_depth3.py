"""Depth-3 coverage probe (9 Dec): what would 3-cut pieces add to the spectrum representation?
A random subsample of the timsTOF natural-product gate queries (np_tune + np_holdout), each
with its decoy (closest mass, different formula). Depth-2 pieces are the production setting
(SheetConfig(with_h=True), <= 300 pieces); depth-3 enumeration is capped (max_pieces 3,000,
max_fragments 20,000) and killed after --timeout seconds per molecule. Reports cumulative
explained intensity (pieces, +-H, -2H) at 20 ppm for depth 2 vs depth 3, true vs decoy.

    python scripts/frag_depth3.py --n 100 --timeout 20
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
from frag_measurements import match, ph  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.sheets import M_H_ATOM, SheetConfig, sheet3  # noqa: E402

RDLogger.DisableLog("rdApp.*")


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def pieces(mol, bar, cfg, timeout):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        sh = sheet3(mol, bar, cfg)
        return None if sh is None else np.asarray(sh.mass, float), False
    except Timeout:
        return None, True
    finally:
        signal.alarm(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet", columns=["qid", "split", "ik14", "is_answer"])
    ans = w[w.is_answer].drop_duplicates("qid").set_index("qid")
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    pool = [q for q in ans.index if q in qr.index and ans.split[q] in ("np_tune", "np_holdout")]
    rng = np.random.default_rng(a.seed)
    qids = list(rng.choice(pool, size=min(a.n, len(pool)), replace=False))
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", sorted(set(ans.ik14)))]).to_pandas().itertuples(index=False))  # fmt: skip
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    allq = [q for q in ans.index if q in qr.index]
    mols = {q: Chem.MolFromSmiles(smi.get(ans.ik14[q], "")) for q in allq}
    mols = {q: m for q, m in mols.items() if m is not None}
    mass = {q: ExactMolWt(m) for q, m in mols.items()}
    form = {q: CalcMolFormula(m) for q, m in mols.items()}
    cfg2 = SheetConfig(with_h=True)
    cfg3 = SheetConfig(with_h=True, max_depth=3, max_pieces=3000, max_fragments=20000)
    rows, meta = [], []
    for i, q in enumerate(qids):
        if q not in mols:
            continue
        others = [o for o in mols if o != q and form[o] != form[q]]
        decoy = min(others, key=lambda o: abs(mass[o] - mass[q]))
        P = {}
        for which, qq in (("true", q), ("decoy", decoy)):
            p2, _ = pieces(mols[qq], bar, cfg2, a.timeout)
            p3, timed_out = pieces(mols[qq], bar, cfg3, a.timeout)
            meta.append({"qid": q, "which": which, "heavy": mols[qq].GetNumHeavyAtoms(),
                         "n2": -1 if p2 is None else len(p2), "n3": -1 if p3 is None else len(p3),
                         "timed_out": timed_out})  # fmt: skip
            P[which] = (p2, p3)
        if any(v[0] is None or v[1] is None for v in P.values()):
            continue
        for row, ad in zip(qr.rows[q], qr.adducts[q], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(it) == 0:
                continue
            if len(it) > 32:
                top = np.argpartition(-it, 31)[:32]
                mz, it = mz[top], it[top]
            it = it / it.max()
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            tot = it.sum()
            for which, (p2, p3) in P.items():
                rec = {"qid": q, "split": ans.split[q], "row": int(row), "which": which}
                for depth, p in (("d2", p2), ("d3", p3)):
                    m1 = match(n, p)
                    m2 = m1 | match(n, ph(p, (-1, 1, 2, 3))) | match(n, p - 2 * M_H_ATOM)
                    rec[f"{depth}_pieces"] = it[m1].sum() / tot
                    rec[f"{depth}_pieces_H"] = it[m2].sum() / tot
                rows.append(rec)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(qids)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    d, m = pd.DataFrame(rows), pd.DataFrame(meta)
    d.to_parquet("build/frag_depth3.parquet")
    m.to_parquet("build/frag_depth3_meta.parquet")
    print(f"\nmolecules {m.qid.nunique()}; timed out at depth 3: {int(m.timed_out.sum())} of {len(m)}; "
          f"pieces median depth 2 {m.n2[m.n2 > 0].median():.0f}, depth 3 {m.n3[m.n3 > 0].median():.0f} "
          f"(capped at 3,000: {int((m.n3 >= 3000).sum())})")
    cols = ["d2_pieces", "d2_pieces_H", "d3_pieces", "d3_pieces_H"]
    g = d.groupby("which")[cols].mean()
    g.loc["excess"] = g.loc["true"] - g.loc["decoy"]
    print("\ncumulative explained intensity (%, 20 ppm); higher = more represented; excess = true - decoy:")
    print((g * 100).round(1).to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

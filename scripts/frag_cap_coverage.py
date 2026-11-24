"""Fragment slots needed at depth 2 (EXPERIMENTS 2026-11-24, "Depth-2 fragment slots").

For a sample of training molecules: the number of depth <= 1 and depth <= 2 fragments, and the
share of the intensity of their spectra's top-3 explained rows (fragment events) whose fragment
survives a cap of N slots, ranked by physics weight (as peakatom.select_fragments: product of
the bond-barrier p_b over the boundary bonds at the default energy) or in enumeration order.

    python scripts/frag_cap_coverage.py --events artifacts/fragevents_full --n 250
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.fragment import FragmentConfig, enumerate_fragments  # noqa: E402
from casmi.models.peakatom import X_DEFAULT, barrier_table  # noqa: E402

CAPS = [128, 256, 512, 1024, 2048]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents_full")
    ap.add_argument("--n", type=int, default=250, help="molecules sampled")
    a = ap.parse_args()
    part = sorted(glob.glob(f"{a.events}/events/part_*.parquet"))[0]
    ev = pq.read_table(part, columns=["ik14", "row", "atoms", "share", "depth"]).to_pandas()
    smi = pd.read_parquet(f"{a.events}/molecules.parquet").set_index("ik14").smiles
    ev = ev[ev.share > 0]
    ev["r"] = ev.groupby("row").share.rank(ascending=False, method="first")
    top = ev[ev.r <= 3]
    bar = barrier_table("artifacts/cleave/bond_barriers")
    rng = np.random.default_rng(0)
    rows = []
    for ik in rng.choice(top.ik14.unique(), a.n, replace=False):
        m = Chem.MolFromSmiles(smi[ik])
        if m is None or m.GetNumAtoms() > 80:
            continue
        fr = enumerate_fragments(m, FragmentConfig(max_depth=2, max_fragments=200_000))
        n1, n2 = int((np.asarray(fr.depth) <= 1).sum()), len(fr.masses)
        bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in m.GetBonds()], np.int64)
        lp = np.log(np.clip(bar.bond_p(m, X_DEFAULT), 1e-4, 1 - 1e-4))
        mem = np.zeros((n2, m.GetNumAtoms()), bool)
        for i, at in enumerate(fr.atoms):
            mem[i, list(at)] = True
        logw = (mem[:, bonds[:, 0]] ^ mem[:, bonds[:, 1]]).astype(float) @ lp
        rank_w = np.empty(n2, int)
        rank_w[np.argsort(-logw, kind="stable")] = np.arange(n2)
        key = {frozenset(at): i for i, at in enumerate(fr.atoms)}
        t = top[top.ik14 == ik]
        for atoms, sh, d in zip(t.atoms, t.share, t.depth, strict=True):
            i = key.get(frozenset(int(x) for x in atoms.split(",")))
            if i is not None:
                rows.append(
                    {"ik": ik, "heavy": m.GetNumAtoms(), "n1": n1, "n2": n2, "share": sh,
                     "depth": d, "rank_w": rank_w[i], "rank_enum": i}
                )  # fmt: skip
    r = pd.DataFrame(rows)
    mol = r.drop_duplicates("ik")
    print(
        f"{len(mol)} molecules (median {mol.heavy.median():.0f} heavy atoms), "
        f"{len(r)} top-3 fragments"
    )
    print(
        f"fragments per molecule: depth <= 1 median {mol.n1.median():.0f} "
        f"(p90 {mol.n1.quantile(0.9):.0f}); depth <= 2 median {mol.n2.median():.0f} "
        f"(p90 {mol.n2.quantile(0.9):.0f}, max {mol.n2.max()})"
    )
    print("top-3 intensity kept (higher is better): cap | by physics weight | enumeration order")
    for c in CAPS:
        kw = (r.share * (r.rank_w < c)).sum() / r.share.sum()
        ke = (r.share * (r.rank_enum < c)).sum() / r.share.sum()
        print(f"  {c:5d} | {kw:.3f} | {ke:.3f}")
    today = (r.share * ((r.depth <= 1) & (r.rank_enum < 128))).sum() / r.share.sum()
    print(f"today (depth 1, first 128 in enumeration order): {today:.3f}")


if __name__ == "__main__":
    main()

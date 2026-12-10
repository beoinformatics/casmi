"""Output resolution of the answer sheet (casmi.sheets): how often two isomers in the main pool
get identical sheets, vs identical Morgan-2 (2048) fingerprints as a reference. Sample of
isomer groups (same formula) from the 638k pool (artifacts/db_np).

    python scripts/sheet_isomer_check.py [--groups 1500] [--depth 2]
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from casmi.sheets import SheetConfig, cells, sheet_from_smiles

CFG = SheetConfig()


def work(args):
    ik, smi = args
    s = sheet_from_smiles(smi, CFG)
    if s is None:
        return ik, None, 0, 0, None
    m = Chem.MolFromSmiles(smi)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)
    return ik, cells(s), len(s.pieces), len(s.pairs), DataStructs.BitVectToText(fp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=1500)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    global CFG
    CFG = SheetConfig(max_depth=a.depth)
    db = pq.read_table("artifacts/db_np/candidates.parquet", columns=["ik14", "smiles", "formula"]).to_pandas()
    g = db.groupby("formula").size()
    iso = g[(g >= 2) & (g <= 12)].index
    rng = np.random.default_rng(0)
    pick = rng.choice(iso, size=min(a.groups, len(iso)), replace=False)
    sub = db[db.formula.isin(set(pick))]
    print(f"pool {len(db):,}; isomer groups 2..12 members {len(iso):,}; sampled {len(pick)} "
          f"groups, {len(sub):,} structures; depth {a.depth}", flush=True)
    t = time.time()
    with Pool(a.workers) as p:
        res = p.map(work, list(zip(sub.ik14, sub.smiles, strict=True)), chunksize=20)
    dt = time.time() - t
    out = {r[0]: r for r in res}
    rows, n_ok = [], 0
    for f, grp in sub.groupby("formula"):
        sheets, fps = {}, {}
        for ik in grp.ik14:
            _, c, npc, npr, fp = out[ik]
            if c is None:
                continue
            n_ok += 1
            sheets.setdefault(c, []).append(ik)
            fps.setdefault(fp, []).append(ik)
        n = sum(len(v) for v in sheets.values())
        if n < 2:
            continue
        twins_sheet = sum(len(v) for v in sheets.values() if len(v) > 1)
        twins_fp = sum(len(v) for v in fps.values() if len(v) > 1)
        rows.append({"formula": f, "n": n, "twins_sheet": twins_sheet, "twins_fp": twins_fp,
                     "both": sum(1 for ik in grp.ik14 if out[ik][1] is not None and
                                 len(sheets[out[ik][1]]) > 1 and len(fps[out[ik][4]]) > 1)})  # fmt: skip
    d = pd.DataFrame(rows)
    sizes = pd.DataFrame([(r[2], r[3]) for r in res if r[1] is not None], columns=["pieces", "pairs"])
    print(f"sheets built {n_ok:,} in {dt:.0f} s ({1000 * dt / max(n_ok, 1):.0f} ms each, "
          f"{a.workers} workers)")
    print("pieces per molecule: median %d, p90 %d, max %d | pairs: median %d, p90 %d, max %d" % (
        sizes.pieces.median(), sizes.pieces.quantile(0.9), sizes.pieces.max(),
        sizes.pairs.median(), sizes.pairs.quantile(0.9), sizes.pairs.max()))
    N = d.n.sum()
    print(f"\nisomer twins (share of structures whose group has another member with an identical "
          f"description; lower is better), {len(d)} groups, {N:,} structures:")
    print(f"  identical sheet (depth {a.depth}):  {d.twins_sheet.sum() / N:.3f}")
    print(f"  identical Morgan-2 2048 bits:        {d.twins_fp.sum() / N:.3f}")
    print(f"  both:                                {d.both.sum() / N:.3f}")
    for lo, hi in ((2, 2), (3, 5), (6, 12)):
        s = d[(d.n >= lo) & (d.n <= hi)]
        if len(s):
            print(f"  groups of {lo}-{hi}: sheet {s.twins_sheet.sum() / s.n.sum():.3f}, "
                  f"fp {s.twins_fp.sum() / s.n.sum():.3f} (n {s.n.sum()})")


if __name__ == "__main__":
    main()

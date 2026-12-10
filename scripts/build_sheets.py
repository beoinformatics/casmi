"""Answer sheets (casmi.sheets) for the main pool (artifacts/db_np, 638k) and all train
structures, deduplicated by ik14. Resumable: parts of ``--chunk`` structures are written to
artifacts/sheets/parts/part_NNNN.parquet and existing parts are skipped. ``--finalize`` builds
artifacts/sheets/compositions.parquet (id, name, counts, mass) and artifacts/sheets/sheets.parquet
(ik14, pieces: list<int32 composition id>, depth: list<int8>, pairs: list<int32> flattened
(parent, child) index pairs into pieces).

    python scripts/build_sheets.py --workers 8          # ~2 h
    python scripts/build_sheets.py --finalize
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.sheets import ELEMENTS, SheetConfig, sheet_from_smiles

OUT = Path("artifacts/sheets")  # overridden by --out
CFG = SheetConfig()


def work(args):
    ik, smi = args
    try:
        s = sheet_from_smiles(smi, CFG)
    except Exception:  # noqa: BLE001 - one bad structure must not stop the build
        s = None
    if s is None:
        return ik, None, None, None
    return ik, s.pieces, s.depth.tolist(), s.pairs.ravel().tolist()


def structures() -> pd.DataFrame:
    db = pq.read_table("artifacts/db_np/candidates.parquet", columns=["ik14", "smiles"]).to_pandas()
    tr = pq.read_table("artifacts/train_ik14.parquet",
                       columns=["ik14", "normalized_smiles"]).to_pandas()  # fmt: skip
    tr = tr.rename(columns={"normalized_smiles": "smiles"})
    allb = pd.concat([db, tr], ignore_index=True).drop_duplicates("ik14")
    allb = allb[allb.smiles.notna()].sort_values("ik14").reset_index(drop=True)
    return allb


def build(workers: int, chunk: int, parts: str = "", reverse: bool = False) -> None:
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    s = structures()
    starts = list(range(0, len(s), chunk))
    if parts:  # 'a-b': part indices a..b inclusive (a pod builds one range, the box another)
        a, b = (int(x) for x in parts.split("-"))
        starts = [k for k in starts if a <= k // chunk <= b]
    if reverse:
        starts = starts[::-1]
    print(f"structures {len(s):,} (pool + train, dedup by ik14); chunk {chunk}; parts "
          f"{starts[0] // chunk}..{starts[-1] // chunk}", flush=True)  # fmt: skip
    t0, n_done = time.time(), 0
    with Pool(workers) as p:
        for k in starts:
            part = OUT / "parts" / f"part_{k // chunk:04d}.parquet"
            if part.exists():
                continue
            rows = p.map(work, list(zip(s.ik14[k:k + chunk], s.smiles[k:k + chunk], strict=True)),
                         chunksize=25)  # fmt: skip
            ok = [r for r in rows if r[1] is not None]
            tbl = pa.table({
                "ik14": [r[0] for r in ok],
                "pieces": pa.array([r[1] for r in ok], type=pa.list_(pa.string())),
                "depth": pa.array([r[2] for r in ok], type=pa.list_(pa.int8())),
                "pairs": pa.array([r[3] for r in ok], type=pa.list_(pa.int32())),
            })
            pq.write_table(tbl, part)
            n_done += 1
            el = time.time() - t0
            print(f"  part {k // chunk} done ({len(rows) - len(ok)} failed) {el / 60:.0f} min, "
                  f"ETA {el / n_done * (len(starts) - n_done) / 60:.0f} min", flush=True)


def finalize() -> None:
    """Stream the parts into sheets.parquet (one row group per part) with a growing composition
    dictionary; memory stays at one part (the all-in-memory version was OOM-killed at 822k)."""
    import re

    from casmi.sheets import _MASS

    parts = sorted((OUT / "parts").glob("part_*.parquet"))
    names: dict[str, int] = {}
    schema = pa.schema([("ik14", pa.string()), ("pieces", pa.list_(pa.int32())),
                        ("depth", pa.list_(pa.int8())), ("pairs", pa.list_(pa.int32()))])  # fmt: skip
    n_rows, npc, npr = 0, [], []
    with pq.ParquetWriter(OUT / "sheets.parquet", schema) as w:
        for part in parts:
            t = pq.read_table(part)
            pcs = t.column("pieces").to_pylist()
            ids = [np.array([names.setdefault(n, len(names)) for n in row], dtype=np.int32)
                   for row in pcs]  # fmt: skip
            dep = [np.asarray(x, dtype=np.int8) for x in t.column("depth").to_pylist()]
            prs = [np.asarray(x, dtype=np.int32) for x in t.column("pairs").to_pylist()]
            w.write_table(pa.table({"ik14": t.column("ik14"),
                                    "pieces": pa.array(ids, type=pa.list_(pa.int32())),
                                    "depth": pa.array(dep, type=pa.list_(pa.int8())),
                                    "pairs": pa.array(prs, type=pa.list_(pa.int32()))}, schema=schema))  # fmt: skip
            n_rows += len(ids)
            npc.extend(len(x) for x in ids)
            npr.extend(len(x) // 2 for x in prs)
            print(f"  {part.name}: {len(ids):,} rows, compositions so far {len(names):,}", flush=True)
    comp = pd.DataFrame({"id": range(len(names)), "name": list(names)})

    def counts(name):
        c = dict(re.findall(r"([A-Z][a-z]?)(\d+)", name))
        return [int(c.get(e, 0)) for e in ELEMENTS]

    cnt = np.array([counts(n) for n in comp.name], dtype=np.int16)
    comp["mass"] = (cnt * np.array([_MASS[e] for e in ELEMENTS])).sum(1)
    h = np.array([int(dict(re.findall(r"([A-Z][a-z]?)(\d+)", n)).get("H", 0)) for n in comp.name])
    if h.any():  # v2 sheets: neutral mass includes the piece's H
        comp["H"] = h.astype(np.int16)
        comp["mass"] = comp["mass"] + h * 1.00782503
    for i, e in enumerate(ELEMENTS):
        comp[e] = cnt[:, i]
    comp.to_parquet(OUT / "compositions.parquet", index=False)
    npc, npr = np.array(npc), np.array(npr)
    print(f"sheets {n_rows:,}; compositions {len(names):,}; pieces/molecule median "
          f"{np.median(npc):.0f} p90 {np.percentile(npc, 90):.0f}; pairs median {np.median(npr):.0f} "
          f"p90 {np.percentile(npr, 90):.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--out", default="artifacts/sheets")
    ap.add_argument("--parts", default="", help="part range a-b (inclusive)")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--with-h", action="store_true", help="v2 sheets: pieces carry H counts")
    a = ap.parse_args()
    OUT = Path(a.out)
    CFG = SheetConfig(with_h=a.with_h)  # module global: forked workers inherit it
    if a.finalize:
        finalize()
    else:
        build(a.workers, a.chunk, a.parts, a.reverse)

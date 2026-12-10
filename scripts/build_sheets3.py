"""v3 answer sheets (casmi.sheets.sheet3: H-aware pieces with atom sets, kept by bond-barrier
probability) for the main pool and the train structures. Resumable parts like build_sheets.py;
``--finalize`` writes flat arrays (memory-mappable) plus compositions and SMILES:

  compositions.parquet  id, name, mass (incl. H), C..I, H
  meta.parquet          ik14, smiles (row order = sheet index)
  p_off.npy (int64), p_val.npy (int32 composition id), p_depth.npy (int8), p_logw.npy (float16),
  p_atoms.npy (uint64, 2 per piece: atom bits 0-63, 64-127), r_off.npy (int64),
  r_val.npy (int16, flattened (parent, child) piece indices), .done

    python scripts/build_sheets3.py --out artifacts/sheets_v3 --workers 60
    python scripts/build_sheets3.py --out artifacts/sheets_v3 --finalize
"""

from __future__ import annotations

import argparse
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from casmi.sheets import _MASS, ELEMENTS, M_H_ATOM, sheet3

RDLogger.DisableLog("rdApp.*")
BARRIERS = "artifacts/models/peakatom_Dcut_d2_np8/bond_barriers"
PROB = "barrier"  # or "bondgnn" (v4: artifacts/models/bondgnn_v1)
BONDGNN = "artifacts/models/bondgnn_v1"
_BAR = None


def work(args):
    global _BAR
    if _BAR is None:
        from casmi.bondtable import BarrierTable

        _BAR = BarrierTable(BARRIERS)
        if PROB == "bondgnn":
            from casmi.sheets import BondGNNProb

            _BAR = BondGNNProb(BONDGNN, fallback=_BAR)
    ik, smi = args
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            m.SetProp("_casmi_smiles", smi)
        s = sheet3(m, _BAR) if m is not None else None
    except Exception:  # noqa: BLE001
        s = None
    if s is None:
        return ik, smi, None
    return ik, smi, (s.pieces, s.depth.tolist(), s.logw.tolist(), s.atoms.ravel().tolist(),
                     s.pairs.ravel().tolist())  # fmt: skip


def structures() -> pd.DataFrame:
    db = pq.read_table("artifacts/db_np/candidates.parquet", columns=["ik14", "smiles"]).to_pandas()
    tr = pq.read_table("artifacts/train_ik14.parquet", columns=["ik14", "normalized_smiles"]).to_pandas()
    tr = tr.rename(columns={"normalized_smiles": "smiles"})
    s = pd.concat([db, tr], ignore_index=True).drop_duplicates("ik14")
    return s[s.smiles.notna()].sort_values("ik14").reset_index(drop=True)


def build(out: Path, workers: int, chunk: int, parts: str) -> None:
    (out / "parts").mkdir(parents=True, exist_ok=True)
    s = structures()
    starts = list(range(0, len(s), chunk))
    if parts:
        a, b = (int(x) for x in parts.split("-"))
        starts = [k for k in starts if a <= k // chunk <= b]
    print(f"structures {len(s):,}; parts {len(starts)}", flush=True)
    t0, n_done = time.time(), 0
    with Pool(workers) as p:
        for k in starts:
            part = out / "parts" / f"part_{k // chunk:04d}.parquet"
            if part.exists():
                continue
            rows = p.map(work, list(zip(s.ik14[k : k + chunk], s.smiles[k : k + chunk], strict=True)),
                         chunksize=25)  # fmt: skip
            ok = [r for r in rows if r[2] is not None]
            pq.write_table(pa.table({
                "ik14": [r[0] for r in ok], "smiles": [r[1] for r in ok],
                "pieces": pa.array([r[2][0] for r in ok], type=pa.list_(pa.string())),
                "depth": pa.array([r[2][1] for r in ok], type=pa.list_(pa.int8())),
                "logw": pa.array([r[2][2] for r in ok], type=pa.list_(pa.float32())),
                "atoms": pa.array([r[2][3] for r in ok], type=pa.list_(pa.uint64())),
                "pairs": pa.array([r[2][4] for r in ok], type=pa.list_(pa.int32())),
            }), part)  # fmt: skip
            n_done += 1
            el = time.time() - t0
            print(f"  part {k // chunk} done ({len(rows) - len(ok)} failed) {el / 60:.0f} min, ETA "
                  f"{el / n_done * (len(starts) - n_done) / 60:.0f} min", flush=True)  # fmt: skip


def finalize(out: Path) -> None:
    parts = sorted((out / "parts").glob("part_*.parquet"))
    names: dict[str, int] = {}
    n_rows = n_p = n_r = 0
    for f in parts:  # sizes
        md = pq.read_table(f, columns=["pieces", "pairs"])
        n_rows += md.num_rows
        n_p += len(md.column("pieces").combine_chunks().values)
        n_r += len(md.column("pairs").combine_chunks().values)
    print(f"rows {n_rows:,}, pieces {n_p:,}, pair entries {n_r:,}", flush=True)
    mm = lambda name, dt, n: np.lib.format.open_memmap(out / name, "w+", dt, (n,))  # noqa: E731
    p_off, r_off = mm("p_off.npy", np.int64, n_rows + 1), mm("r_off.npy", np.int64, n_rows + 1)
    p_val, p_dep = mm("p_val.npy", np.int32, n_p), mm("p_depth.npy", np.int8, n_p)
    p_lw, p_at = mm("p_logw.npy", np.float16, n_p), mm("p_atoms.npy", np.uint64, 2 * n_p)
    r_val = mm("r_val.npy", np.int16, n_r)
    p_off[0] = r_off[0] = 0
    iks, smis, i, jp, jr = [], [], 0, 0, 0
    for f in parts:
        t = pq.read_table(f)
        nr = t.num_rows
        iks += t.column("ik14").to_pylist()
        smis += t.column("smiles").to_pylist()
        pc = t.column("pieces").combine_chunks()
        ids = np.array([names.setdefault(x, len(names)) for x in pc.values.to_pylist()], np.int32)
        po = np.asarray(pc.offsets)
        pr = t.column("pairs").combine_chunks()
        ro, rv = np.asarray(pr.offsets), np.asarray(pr.values)
        p_off[i + 1 : i + nr + 1] = jp + po[1:]
        r_off[i + 1 : i + nr + 1] = jr + ro[1:]
        p_val[jp : jp + len(ids)] = ids
        p_dep[jp : jp + len(ids)] = np.asarray(t.column("depth").combine_chunks().values)
        p_lw[jp : jp + len(ids)] = np.asarray(t.column("logw").combine_chunks().values)
        p_at[2 * jp : 2 * (jp + len(ids))] = np.asarray(t.column("atoms").combine_chunks().values)
        r_val[jr : jr + len(rv)] = rv.astype(np.int16)
        i, jp, jr = i + nr, jp + len(ids), jr + len(rv)
        print(f"  {f.name}: compositions so far {len(names):,}", flush=True)
    for m in (p_off, r_off, p_val, p_dep, p_lw, p_at, r_val):
        m.flush()
    pd.DataFrame({"ik14": iks, "smiles": smis}).to_parquet(out / "meta.parquet", index=False)
    comp = pd.DataFrame({"id": range(len(names)), "name": list(names)})
    cnt = []
    for x in comp.name:
        c = dict(re.findall(r"([A-Z][a-z]?)(\d+)", x))
        cnt.append([int(c.get(e, 0)) for e in (*ELEMENTS, "H")])
    cnt = np.array(cnt, np.int16)
    for k, e in enumerate((*ELEMENTS, "H")):
        comp[e] = cnt[:, k]
    comp["mass"] = (cnt[:, :-1] * np.array([_MASS[e] for e in ELEMENTS])).sum(1) + cnt[:, -1] * M_H_ATOM
    comp.to_parquet(out / "compositions.parquet", index=False)
    (out / ".done").touch()
    print(f"done: sheets {n_rows:,}, compositions {len(names):,}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/sheets_v3")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--parts", default="")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--prob", default="barrier", choices=["barrier", "bondgnn"])
    a = ap.parse_args()
    PROB = a.prob  # module global: forked workers inherit it
    if a.finalize:
        finalize(Path(a.out))
    else:
        build(Path(a.out), a.workers, a.chunk, a.parts)

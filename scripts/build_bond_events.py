"""Per-molecule cleavage observations for the bond-stability GNN -> artifacts/cleave/bond_events/.

Same spectra and labels as scripts/build_bond_table.py (family-honest training rows, observe():
an ion of either piece of a single cleavage matches a peak >= 1 % of the base peak), but kept
per molecule instead of per bond key, aggregated over the molecule's spectra:

  molecules.parquet  mol (int), smiles, split ("train" / "holdout", 10 % of structures by a hash
                     of the SMILES, so all spectra of a structure share one side)
  events.parquet     mol, kind (0 bridge / 1 ring), b1, b2 (RDKit bond indices; b2 = -1 for a
                     bridge), x_bin (casmi.bondtable.X_EDGES; -1 CE unknown), n, k

    python scripts/build_bond_events.py --spectra 200000 --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from build_bond_table import observe  # noqa: E402  (scripts/ on sys.path when run as a script)

from casmi.candidates.library import SpectralLibrary


def one(job):
    r = observe(job)
    if r is None:
        return None
    _, eb, obs = r
    return (
        job[2],
        eb,
        [(0 if k == "bridge" else 1, b[0], b[1] if len(b) > 1 else -1, h) for k, b, h in obs],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="artifacts/cleave/bond_events")
    args = ap.parse_args()
    build(args.spectra, args.workers, args.out)


def build(n_spectra: int, workers: int, out_dir: str) -> None:
    t = pq.read_table(
        "artifacts/cleave/labels_all.parquet", columns=["row", "smiles", "mode", "max_mz", "ce"]
    ).to_pandas()
    t = t.drop_duplicates("row").sample(frac=1.0, random_state=0).head(n_spectra)
    print(f"{len(t)} spectra, {t.smiles.nunique()} structures", flush=True)
    lib = SpectralLibrary("artifacts/library")
    jobs = []
    pos_ = t["mode"] == "positive"
    for r, smi, pos, prec, ce in zip(t.row, t.smiles, pos_, t.max_mz, t.ce, strict=True):
        mz, it = lib.spectrum(r)
        jobs.append((np.array(mz, float), np.array(it, float), smi, pos, prec, ce))
    del lib
    mol_of: dict[str, int] = {}
    cols = {c: [] for c in ("mol", "kind", "b1", "b2", "x_bin", "hit")}
    t0 = time.time()
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(one, jobs, chunksize=64), 1):
            if res is None:
                continue
            smi, eb, obs = res
            if not obs:
                continue
            m = mol_of.setdefault(smi, len(mol_of))
            a = np.array(obs, dtype=np.int64)
            cols["mol"].append(np.full(len(a), m, np.int32))
            cols["kind"].append(a[:, 0].astype(np.int8))
            cols["b1"].append(a[:, 1].astype(np.int16))
            cols["b2"].append(a[:, 2].astype(np.int16))
            cols["x_bin"].append(np.full(len(a), eb, np.int8))
            cols["hit"].append(a[:, 3].astype(bool))
            if i % 20000 == 0:
                print(
                    f"  {i} spectra, {len(mol_of)} molecules, {time.time() - t0:.0f}s", flush=True
                )
    ev = pd.DataFrame({c: np.concatenate(v) for c, v in cols.items()})
    ev = (
        ev.groupby(["mol", "kind", "b1", "b2", "x_bin"], as_index=False)
        .agg(n=("hit", "size"), k=("hit", "sum"))
        .astype({"n": np.int32, "k": np.int32})
    )
    mols = pd.DataFrame({"smiles": list(mol_of), "mol": list(mol_of.values())})
    h = mols.smiles.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 10)
    mols["split"] = np.where(h == 0, "holdout", "train")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mols.to_parquet(out / "molecules.parquet", index=False)
    ev.to_parquet(out / "events.parquet", index=False)
    print(
        f"{len(mols)} molecules ({(mols.split == 'holdout').sum()} holdout), {len(ev)} rows, "
        f"{ev.n.sum()} observations, observed {ev.k.sum() / ev.n.sum():.3f}, "
        f"{time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()

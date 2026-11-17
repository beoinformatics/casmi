"""Curated main-pool candidate DB: a documented subset of artifacts/db (2-tier architecture).

    python scripts/build_db_tier.py --out artifacts/db_cur --min-pmid 5 --min-syn 20 --dep-np

Keeps every train and COCONUT structure plus the PubChem rows with n_pmid >= --min-pmid OR
n_syn >= --min-syn OR (--dep-np) an NP-database depositor (NP Atlas, HMDB, MWB, ChEBI, LIPID MAPS).
Spectral-library depositor flags are never used to select rows (leak rule, decisions 2026-11-15).
Writes candidates.parquet, cid_meta.parquet, fp_morgan2_2048.npy (+ .json, _bad.npy) and a copy
of source_ik14.parquet, all row-aligned and mass-sorted like the source DB, so the directory is a
drop-in for cfg "db" / the evaluator's db path.

Why (2026-11-17): on validation, COCONUT + train alone (0.70M) hold 92 % of the np_holdout and
48 % of the nplib answers vs 94 % / 50 % for the 2.84M DB, at a third of the candidates per
window; the 0.48 public pipelines use a ~0.5M curated main pool.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROW_GROUP = 65_536


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/db")
    ap.add_argument("--out", default="artifacts/db_cur")
    ap.add_argument("--min-pmid", type=int, default=5)
    ap.add_argument("--min-syn", type=int, default=20)
    ap.add_argument("--dep-np", action="store_true")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    db = pq.read_table(src / "candidates.parquet")
    db = db.drop([c for c in db.column_names if c.startswith("__")])
    meta = pq.read_table(src / "cid_meta.parquet")
    if meta.num_rows != db.num_rows:
        raise ValueError("cid_meta is not row-aligned with candidates")
    keep = pc.or_(db["in_train"], db["in_coconut"])
    pub = pc.or_(
        pc.greater_equal(db["n_pmid"], args.min_pmid),
        pc.greater_equal(meta["n_syn"], args.min_syn),
    )
    if args.dep_np:
        pub = pc.or_(pub, meta["dep_np"])
    in_tier = pc.and_(db["in_pubchem"], pub)
    keep = pc.or_(keep, in_tier).to_numpy(zero_copy_only=False)
    # in_pubchem := "in the curated PubChem tier". A train structure kept only as a train row must
    # not count as externally sourced, or the evaluator's c2e would keep a truth that an
    # untrained compound could never reach through this pool (in_pubchem is no model feature).
    db = db.set_column(db.column_names.index("in_pubchem"), "in_pubchem", in_tier)
    idx = np.flatnonzero(keep)
    print(f"{len(idx):,} of {db.num_rows:,} rows kept", flush=True)

    take = pa.array(idx)
    pq.write_table(db.take(take), out / "candidates.parquet", row_group_size=ROW_GROUP)
    pq.write_table(meta.take(take), out / "cid_meta.parquet")
    fp = np.load(src / "fp_morgan2_2048.npy", mmap_mode="r")
    sub = np.lib.format.open_memmap(
        out / "fp_morgan2_2048.npy", mode="w+", dtype=fp.dtype, shape=(len(idx), fp.shape[1])
    )
    for s in range(0, len(idx), 1 << 20):
        sub[s : s + (1 << 20)] = fp[idx[s : s + (1 << 20)]]
    sub.flush()
    cfg = json.loads((src / "fp_morgan2_2048.json").read_text())
    cfg["rows"] = int(len(idx))
    (out / "fp_morgan2_2048.json").write_text(json.dumps(cfg))
    bad = np.load(src / "fp_morgan2_2048_bad.npy")
    np.save(out / "fp_morgan2_2048_bad.npy", np.searchsorted(idx, bad[np.isin(bad, idx)]))
    if (src / "source_ik14.parquet").exists():
        shutil.copy(src / "source_ik14.parquet", out / "source_ik14.parquet")
    rule = {k: v for k, v in vars(args).items() if k not in ("src", "out")}
    (out / "tier.json").write_text(json.dumps({"rule": rule, "rows": int(len(idx))}, indent=1))
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()

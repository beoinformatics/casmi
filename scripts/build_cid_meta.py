"""Documentation-depth metadata for the candidate DB (Phase 5 prior features).

    python scripts/build_cid_meta.py --stage flags   # PubChem depositor flags per IK14 (~15 min)
    python scripts/build_cid_meta.py --stage join    # + per-CID counts -> cid_meta.parquet

Inputs (all public-domain PubChem bulk data, see AGENTS.md 2026-11-15 approvals):
  data/external/pubchem/sources/src_<depositor>.txt   CIDs deposited by each source, fetched with
      PUG REST ``/substance/sourceall/<name>/cids/TXT`` (MoNA via listkey paging)
  data/external/pubchem/CID-InChI-Key.gz              cid \\t InChI \\t InChIKey (CID -> IK14)
  data/external/pubchem/CID-SID.gz                    cid \\t sid       (substance count per CID)
  data/external/pubchem/CID-Synonym-filtered.gz       cid \\t synonym  (synonym count per CID)

Flags are aggregated over every CID sharing the IK14 (stereo forms, salts collapse), so a MoNA
deposit of one stereoisomer flags the whole 2D structure. Counts (n_sid, n_syn) are taken for the
DB's representative CID (min CID of the group), which is almost always the parent compound.

Output: artifacts/db/cid_meta.parquet aligned row-for-row with artifacts/db/candidates.parquet,
columns ik14, n_sid, n_syn, dep_<source>... (bool), dep_spectral (MoNA | MassBank | NIST MS),
dep_np (NP Atlas | HMDB | Metabolomics Workbench | ChEBI | LIPID MAPS).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc_
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_db import _filter_gz  # noqa: E402

# depositor file stem -> short column name
SOURCES = {
    "MassBank_of_North_America__MoNA_": "mona",
    "MassBank_Europe": "massbank",
    "NIST_Mass_Spectrometry_Data_Center": "nist_ms",
    "NIST_Chemistry_WebBook": "nist_webbook",
    "Human_Metabolome_Database__HMDB_": "hmdb",
    "Metabolomics_Workbench": "mwb",
    "The_Natural_Products_Atlas": "npatlas",
    "ChEBI": "chebi",
    "LIPID_MAPS": "lipidmaps",
    "Biological_Magnetic_Resonance_Data_Bank__BMRB_": "bmrb",
    "West_Coast_Metabolomics_Center_UC_Davis": "wcmc",
}
SPECTRAL = ("mona", "massbank", "nist_ms")
NP = ("npatlas", "hmdb", "mwb", "chebi", "lipidmaps")


def load_sources(src_dir: Path) -> dict[str, np.ndarray]:
    out = {}
    for stem, name in SOURCES.items():
        f = src_dir / f"src_{stem}.txt"
        if not f.exists():
            print(f"missing {f}", flush=True)
            continue
        cids = pd.read_csv(f, header=None, dtype=np.int64)[0].to_numpy()
        out[name] = np.unique(cids)
        print(f"{name}: {len(out[name])} cids", flush=True)
    return out


def stage_flags(args) -> None:
    """IK14 -> depositor flags, via a filtered stream of CID-InChI-Key.gz."""
    pc = Path(args.pubchem)
    srcs = load_sources(pc / "sources")
    union = np.unique(np.concatenate(list(srcs.values())))
    print(f"{len(union)} distinct deposited CIDs; streaming CID-InChI-Key.gz", flush=True)
    t0 = time.time()
    key = _filter_gz(
        pc / "CID-InChI-Key.gz",
        ["cid", "inchi", "inchikey"],
        {"cid": pa.int64(), "inchi": pa.string(), "inchikey": pa.string()},
        pa.array(union),
        post=lambda t: pa.table(
            {"cid": t["cid"], "ik14": pc_.utf8_slice_codeunits(t["inchikey"], 0, 14)}
        ),
    ).to_pandas()
    print(f"{len(key)} CIDs mapped in {time.time() - t0:.0f}s", flush=True)
    for name, cids in srcs.items():
        key[f"dep_{name}"] = key.cid.isin(cids)
    flags = key.drop(columns="cid").groupby("ik14").any().reset_index()
    out = Path(args.out).with_name("source_ik14.parquet")
    flags.to_parquet(out, index=False)
    print(f"{len(flags)} flagged IK14 -> {out}", flush=True)


def read_counts(path: Path, cids: np.ndarray) -> pd.Series | None:
    """cid \\t count TSV (from ``zcat X.gz | cut -f1 | uniq -c``), streamed and filtered to
    ``cids`` -> Series indexed by cid. (125M rows: reading it whole with pandas runs out of RAM.)"""
    if not path.exists():
        print(f"missing {path}", flush=True)
        return None
    from pyarrow import csv

    want = pa.array(np.unique(cids))
    reader = csv.open_csv(
        str(path),
        read_options=csv.ReadOptions(column_names=["cid", "n"], block_size=1 << 24),
        parse_options=csv.ParseOptions(delimiter="\t"),
        convert_options=csv.ConvertOptions(column_types={"cid": pa.int64(), "n": pa.int64()}),
    )
    parts = []
    for batch in reader:
        t = pa.Table.from_batches([batch])
        t = t.filter(pc_.is_in(t["cid"], value_set=want))
        if t.num_rows:
            parts.append(t)
    df = pa.concat_tables(parts).to_pandas()
    print(f"{path.name}: {len(df)} of {len(want)} DB cids have counts", flush=True)
    return df.set_index("cid").n


def stage_join(args) -> None:
    db = pq.read_table(args.db, columns=["ik14", "cid"]).to_pandas()
    flags = pd.read_parquet(Path(args.out).with_name("source_ik14.parquet"))
    meta = db.merge(flags, on="ik14", how="left")
    dep_cols = [c for c in meta.columns if c.startswith("dep_")]
    meta[dep_cols] = meta[dep_cols].fillna(False).astype(bool)
    meta["dep_spectral"] = meta[[f"dep_{s}" for s in SPECTRAL if f"dep_{s}" in meta]].any(axis=1)
    meta["dep_np"] = meta[[f"dep_{s}" for s in NP if f"dep_{s}" in meta]].any(axis=1)
    counts = Path(args.counts)
    for col, fn in (("n_sid", "cid_nsid.tsv"), ("n_syn", "cid_nsyn.tsv")):
        s = read_counts(counts / fn, meta.cid.to_numpy())
        meta[col] = meta.cid.map(s).fillna(0).astype(np.int32) if s is not None else np.int32(0)
    meta = meta.drop(columns="cid")
    meta.to_parquet(args.out, index=False)
    print(f"{len(meta)} rows -> {args.out}")
    print(meta.drop(columns="ik14").mean(numeric_only=True).to_string(float_format="{:.4f}".format))


def dense_counts(path: Path, max_cid: int) -> np.ndarray:
    """cid \\t count TSV -> int32 array indexed by cid (0 where absent); ~0.7 GB for PubChem."""
    from pyarrow import csv

    out = np.zeros(max_cid + 1, np.int32)
    reader = csv.open_csv(
        str(path),
        read_options=csv.ReadOptions(column_names=["cid", "n"], block_size=1 << 24),
        parse_options=csv.ParseOptions(delimiter="\t"),
        convert_options=csv.ConvertOptions(column_types={"cid": pa.int64(), "n": pa.int64()}),
    )
    for batch in reader:
        cid = batch.column(0).to_numpy()
        n = batch.column(1).to_numpy()
        ok = cid <= max_cid
        out[cid[ok]] = np.minimum(n[ok], np.iinfo(np.int32).max)
    return out


def stage_join_stream(args) -> None:
    """Row-group-streamed join for the 90M full DB (the pandas merge of stage_join needs far more
    than the container's 11 GB). Same columns as stage_join; flags from --flags."""
    pf = pq.ParquetFile(args.db)
    flags = pq.read_table(args.flags)
    dep_src = [c for c in flags.column_names if c.startswith("dep_")]
    fk = pd.Index(flags["ik14"].to_numpy(zero_copy_only=False))  # hashed once
    max_cid = 0
    for i in range(pf.num_row_groups):
        c = pc_.max(pf.read_row_group(i, columns=["cid"])["cid"]).as_py()
        max_cid = max(max_cid, c or 0)
    print(f"max cid {max_cid:,}; loading counts", flush=True)
    counts = Path(args.counts)
    nsid = dense_counts(counts / "cid_nsid.tsv", max_cid)
    nsyn = dense_counts(counts / "cid_nsyn.tsv", max_cid)
    writer = None
    t0 = time.time()
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=["ik14", "cid"])
        pos = fk.get_indexer(rg["ik14"].to_numpy(zero_copy_only=False))  # -1 = no flags
        hit = pos >= 0
        cols = {"ik14": rg["ik14"]}
        hidx = np.where(hit, pos, 0)
        for c in dep_src:
            v = flags[c].to_numpy(zero_copy_only=False)[hidx]
            cols[c] = pa.array(v & hit)
        spec = np.zeros(rg.num_rows, bool)
        npf = np.zeros(rg.num_rows, bool)
        for s in SPECTRAL:
            if f"dep_{s}" in cols:
                spec |= cols[f"dep_{s}"].to_numpy(zero_copy_only=False)
        for s in NP:
            if f"dep_{s}" in cols:
                npf |= cols[f"dep_{s}"].to_numpy(zero_copy_only=False)
        cols["dep_spectral"], cols["dep_np"] = pa.array(spec), pa.array(npf)
        cid = rg["cid"].fill_null(0).to_numpy()
        cid = np.clip(cid, 0, max_cid)
        cols["n_sid"] = pa.array(np.where(cid > 0, nsid[cid], 0).astype(np.int32))
        cols["n_syn"] = pa.array(np.where(cid > 0, nsyn[cid], 0).astype(np.int32))
        t = pa.table(cols)
        if writer is None:
            writer = pq.ParquetWriter(args.out, t.schema)
        writer.write_table(t)
        if i % 100 == 0:
            print(f"  row group {i}/{pf.num_row_groups} ({time.time() - t0:.0f}s)", flush=True)
    writer.close()
    print(f"{pf.metadata.num_rows:,} rows -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["flags", "join", "join_stream"], required=True)
    ap.add_argument(
        "--flags", default="artifacts/db/source_ik14.parquet", help="join_stream: IK14 flags"
    )
    ap.add_argument("--pubchem", default="data/external/pubchem")
    ap.add_argument("--counts", default="data/external/pubchem", help="dir with cid_n{sid,syn}.tsv")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--out", default="artifacts/db/cid_meta.parquet")
    args = ap.parse_args()
    if not re.match(r"[\w./-]+$", args.out):
        raise SystemExit("bad --out")
    {"flags": stage_flags, "join": stage_join, "join_stream": stage_join_stream}[args.stage](args)


if __name__ == "__main__":
    main()

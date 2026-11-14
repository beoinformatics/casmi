"""Full-PubChem candidate DB (decision 2026-11-14, after LB 0.175): every PubChem CID in the mass
range, + COCONUT + train, deduplicated by standard InChIKey14, with documentation-prior columns.

    python scripts/build_db_full.py        # -> artifacts/db_full/candidates.parquet

Stages (each resumable; delete the stage dir to redo it):
 1. stream-filter the three CID-*.gz files to parquet parts -> pubchem/full/{mass,key,smi}
 2. join by CID range (files are CID-sorted, so each range is small) artifacts/pubchem/full/joined
 3. per mass bin: dedup by IK14 + union COCONUT/train + sort; concatenate bins

Same filters as scripts/build_db.py. Extra columns: n_syn (PubChem filtered synonyms, max over
CIDs of the IK14) besides n_pmid / n_cids.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import csv

ELEMENT_RE = r"^(C|H|N|O|P|S|F|Cl|Br|I|[0-9])+$"
HAS_CARBON_RE = r"C([^l]|$)"


def stream(path: Path, names, types, keep, out_dir: Path, transform, rows_per_part=8_000_000):
    """Stream a gz TSV, apply transform(table) -> table, write parquet parts."""
    if (out_dir / "_DONE").exists():
        print(f"{out_dir.name}: cached", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = csv.open_csv(
        pa.input_stream(str(path), compression="gzip"),
        read_options=csv.ReadOptions(column_names=names, block_size=1 << 24, use_threads=False),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(column_types=types, include_columns=keep),
    )
    buf, n_buf, part, n_in, n_out, t0 = [], 0, 0, 0, 0, time.time()
    for batch in reader:
        t = transform(pa.Table.from_batches([batch]))
        n_in += batch.num_rows
        if t.num_rows:
            buf.append(t)
            n_buf += t.num_rows
        if n_buf >= rows_per_part:
            pq.write_table(pa.concat_tables(buf), out_dir / f"part_{part:04d}.parquet")
            part, n_out, buf, n_buf = part + 1, n_out + n_buf, [], 0
            print(
                f"{out_dir.name}: in={n_in:,} out={n_out:,} ({time.time() - t0:.0f}s)", flush=True
            )
    if buf:
        pq.write_table(pa.concat_tables(buf), out_dir / f"part_{part:04d}.parquet")
        n_out += n_buf
    (out_dir / "_DONE").write_text(f"{n_in} {n_out}\n")
    print(f"{out_dir.name}: done in={n_in:,} out={n_out:,} ({time.time() - t0:.0f}s)", flush=True)


def build(args) -> None:
    pcdir, work = Path(args.pubchem), Path(args.work)
    i64, s = pa.int64(), pa.string()

    def t_mass(t):
        f = t["formula"]
        m = pc.and_(
            pc.and_(
                pc.greater_equal(t["mass"], args.mass_min), pc.less_equal(t["mass"], args.mass_max)
            ),
            pc.and_(
                pc.match_substring_regex(f, ELEMENT_RE), pc.match_substring_regex(f, HAS_CARBON_RE)
            ),
        )
        return t.filter(m)

    def t_key(t):
        t = t.filter(pc.invert(pc.match_substring(t["inchi"], "/i")))
        return pa.table({"cid": t["cid"], "ik14": pc.utf8_slice_codeunits(t["inchikey"], 0, 14)})

    def t_smi(t):
        return t.filter(pc.invert(pc.match_substring(t["smiles"], ".")))

    stream(
        pcdir / "CID-Mass.gz",
        ["cid", "formula", "mass", "exact"],
        {"cid": i64, "formula": s, "mass": pa.float64()},
        ["cid", "formula", "mass"],
        work / "mass",
        t_mass,
    )
    stream(
        pcdir / "CID-InChI-Key.gz",
        ["cid", "inchi", "inchikey"],
        {"cid": i64, "inchi": s, "inchikey": s},
        ["cid", "inchi", "inchikey"],
        work / "key",
        t_key,
    )
    stream(
        pcdir / "CID-SMILES.gz",
        ["cid", "smiles"],
        {"cid": i64, "smiles": s},
        ["cid", "smiles"],
        work / "smi",
        t_smi,
    )

    con = duckdb.connect()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"SET memory_limit='{args.memory}'; SET threads={args.threads}; "
        f"SET temp_directory='{tmp}'; SET preserve_insertion_order=false;"
    )

    # 2. join by CID range
    joined = work / "joined"
    if not (joined / "_DONE").exists():
        joined.mkdir(parents=True, exist_ok=True)
        max_cid = con.execute(
            f"SELECT max(cid) FROM read_parquet('{work}/mass/*.parquet')"
        ).fetchone()[0]
        step = args.cid_step
        t0 = time.time()
        for i, lo in enumerate(range(0, max_cid + 1, step)):
            hi = lo + step
            con.execute(f"""
                COPY (
                  SELECT m.cid, k.ik14, s.smiles, m.formula, m.mass,
                         coalesce(p.n_pmid, 0) AS n_pmid, coalesce(y.n_syn, 0) AS n_syn
                  FROM (SELECT * FROM read_parquet('{work}/mass/*.parquet')
                        WHERE cid >= {lo} AND cid < {hi}) m
                  JOIN (SELECT * FROM read_parquet('{work}/key/*.parquet')
                        WHERE cid >= {lo} AND cid < {hi}) k USING (cid)
                  JOIN (SELECT * FROM read_parquet('{work}/smi/*.parquet')
                        WHERE cid >= {lo} AND cid < {hi}) s USING (cid)
                  LEFT JOIN (SELECT * FROM read_parquet('{args.pmid}')
                             WHERE cid >= {lo} AND cid < {hi}) p USING (cid)
                  LEFT JOIN (SELECT * FROM read_parquet('{args.syn}')
                             WHERE cid >= {lo} AND cid < {hi}) y USING (cid)
                ) TO '{joined}/range_{i:04d}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
            print(f"joined cid<{hi:,} ({time.time() - t0:.0f}s)", flush=True)
        (joined / "_DONE").write_text("ok\n")

    # 3. dedup + union + sort, one mass bin at a time. Identical IK14 => identical formula =>
    # identical mass, so dedup never crosses bins (up to rounding at bin edges; checked below).
    t0 = time.time()
    con.execute(f"""
        CREATE TEMP TABLE coco AS
        SELECT substr(standard_inchi_key, 1, 14) AS ik14,
               arg_min(canonical_smiles, identifier) AS smiles,
               arg_min(molecular_formula, identifier) AS formula,
               arg_min(exact_molecular_weight::DOUBLE, identifier) AS mass,
               max(np_likeness::DOUBLE) AS coconut_np
        FROM read_csv('{args.coconut}', header=true, all_varchar=true)
        WHERE standard_inchi_key IS NOT NULL AND NOT contains(canonical_smiles, '.')
          AND exact_molecular_weight::DOUBLE BETWEEN {args.mass_min} AND {args.mass_max}
          AND regexp_full_match(molecular_formula, '{ELEMENT_RE}')
          AND regexp_matches(molecular_formula, '{HAS_CARBON_RE}')
        GROUP BY 1""")
    con.execute(f"""
        CREATE TEMP TABLE trn AS
        SELECT t.inchikey14 AS ik14, min(t.normalized_smiles) AS smiles,
               any_value(i.formula) AS formula, any_value(i.mass) AS mass
        FROM (SELECT DISTINCT inchikey14, normalized_smiles FROM read_parquet('{args.train}')) t
        JOIN read_parquet('{args.ik14}') i USING (normalized_smiles) GROUP BY 1""")
    # bin edges at equal-count quantiles of the PubChem masses
    # (computed from a 1-in-10 sample in numpy; DuckDB quantiles over 110M rows ran out of memory)
    sample = np.concatenate(
        [
            pq.read_table(f, columns=["mass"]).column(0).to_numpy()[::10]
            for f in sorted(joined.glob("*.parquet"))
        ]
    )
    edges = np.quantile(sample, np.arange(1, args.bins) / args.bins).tolist()
    del sample
    edges = [args.mass_min - 1.0, *edges, args.mass_max + 1.0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bins_dir = Path(args.tmp) / "db_bins"
    bins_dir.mkdir(parents=True, exist_ok=True)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        f = bins_dir / f"bin_{b:03d}.parquet"
        if f.exists():
            continue
        rng = f"mass >= {lo!r} AND mass < {hi!r}"
        con.execute(f"""
            COPY (
              WITH pc AS (
                SELECT ik14, min(cid) AS cid, count(*) AS n_cids, max(n_pmid) AS n_pmid,
                       max(n_syn) AS n_syn, arg_min(smiles, cid) AS smiles,
                       arg_min(formula, cid) AS formula, arg_min(mass, cid) AS mass
                FROM read_parquet('{joined}/*.parquet') WHERE {rng} GROUP BY ik14),
              co AS (SELECT * FROM coco WHERE {rng}),
              tr AS (SELECT * FROM trn WHERE {rng})
              SELECT ik14,
                     coalesce(pc.smiles, co.smiles, tr.smiles) AS smiles,
                     coalesce(pc.formula, co.formula, tr.formula) AS formula,
                     coalesce(pc.mass, co.mass, tr.mass) AS mass,
                     pc.cid, coalesce(pc.n_cids, 0) AS n_cids, coalesce(pc.n_pmid, 0) AS n_pmid,
                     coalesce(pc.n_syn, 0) AS n_syn,
                     pc.ik14 IS NOT NULL AS in_pubchem, co.ik14 IS NOT NULL AS in_coconut,
                     tr.ik14 IS NOT NULL AS in_train, co.coconut_np
              FROM pc FULL OUTER JOIN co USING (ik14) FULL OUTER JOIN tr USING (ik14)
              ORDER BY mass
            ) TO '{f}' (FORMAT parquet, COMPRESSION zstd)""")
        print(f"bin {b + 1}/{args.bins} [{lo:.3f}, {hi:.3f}) ({time.time() - t0:.0f}s)", flush=True)
    # concatenate bins in order into one mass-sorted file with fixed row groups
    writer, n = None, 0
    for b in range(args.bins):
        t = pq.read_table(bins_dir / f"bin_{b:03d}.parquet")
        if writer is None:
            writer = pq.ParquetWriter(out, t.schema, compression="zstd")
        writer.write_table(t, row_group_size=args.row_group)
        n += t.num_rows
    writer.close()
    print(
        f"wrote {out}: {n:,} rows ({out.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f}s)",
        flush=True,
    )
    print(
        con.sql(f"""SELECT count(*) n, count(DISTINCT ik14) n_ik14,
        sum(in_pubchem::INT) pubchem, sum(in_coconut::INT) coconut, sum(in_train::INT) train
        FROM read_parquet('{out}')""")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubchem", default="data/external/pubchem")
    ap.add_argument("--pmid", default="artifacts/pubchem/pmid_cids.parquet")
    ap.add_argument("--syn", default="artifacts/pubchem/syn_cids.parquet")
    ap.add_argument("--coconut", default="data/external/coconut/coconut_csv-11-2026.csv")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--work", default="artifacts/pubchem/full")
    ap.add_argument("--tmp", default="artifacts/duckdb_tmp")
    ap.add_argument("--out", default="artifacts/db_full/candidates.parquet")
    ap.add_argument("--mass-min", type=float, default=140.0)
    ap.add_argument("--mass-max", type=float, default=1200.0)
    ap.add_argument("--cid-step", type=int, default=10_000_000)
    ap.add_argument("--row-group", type=int, default=65_536)
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--memory", default="3GB")
    ap.add_argument("--threads", type=int, default=2)
    build(ap.parse_args())


if __name__ == "__main__":
    main()

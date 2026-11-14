"""Build the candidate DB: PubChem + COCONUT + train structures, deduplicated by InChIKey14.

    python scripts/build_db.py            # -> artifacts/db/candidates.parquet (mass-sorted)

Inputs (downloaded once, see meta/phase2_notes in EXPERIMENTS.md):
  data/external/pubchem/CID-Mass.gz        cid \\t formula \\t monoisotopic mass \\t exact mass
  data/external/pubchem/CID-InChI-Key.gz   cid \\t InChI \\t InChIKey
  data/external/pubchem/CID-SMILES.gz      cid \\t SMILES
  data/external/coconut/coconut_csv-11-2026.csv
  data/raw/train.parquet + artifacts/train_ik14.parquet

PubChem is restricted to compounds with >= --min-pmid literature references (CID-PMID.gz,
aggregated to artifacts/pubchem/pmid_cids.parquet): 2.59M of ~120M CIDs.

Filters: monoisotopic mass in [140, 1200], elements in {C,H,N,O,P,S,F,Cl,Br,I} with at least one
C, no net charge in the formula, no '.' (multi-component) in the SMILES, and no isotope layer in
the InChI. Deduplication is by *standard* InChIKey14. That's cheap and needs no RDKit. The
metric-exact IK14 (tautomer-canonical) is computed only for final guesses, in casmi.chem.

Output columns: ik14, smiles, formula, mass, cid (min PubChem CID or null), n_cids, n_pmid,
in_pubchem, in_coconut, in_train, coconut_np (COCONUT NP-likeness or null).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc_
import pyarrow.parquet as pq
from pyarrow import csv

ELEMENT_RE = r"^(C|H|N|O|P|S|F|Cl|Br|I|[0-9])+$"
HAS_CARBON_RE = r"C([^l]|$)"


def _filter_gz(path: Path, names, types, cids: pa.Array, post=None) -> pa.Table:
    """Stream a gzipped headerless TSV and keep rows whose cid is in `cids`."""
    stream = pa.input_stream(str(path), compression="gzip")
    reader = csv.open_csv(
        stream,
        read_options=csv.ReadOptions(column_names=names, block_size=1 << 24, use_threads=False),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(column_types=types),
    )
    parts = []
    for batch in reader:
        t = pa.Table.from_batches([batch])
        t = t.filter(pc_.is_in(t["cid"], value_set=cids))
        if post is not None and t.num_rows:
            t = post(t)
        if t.num_rows:
            parts.append(t)
    return pa.concat_tables(parts) if parts else pa.table({n: [] for n in names})


def build(args) -> None:
    pc = Path(args.pubchem)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory}'; SET threads={args.threads};")
    con.execute(f"SET temp_directory='{tmp}'; SET preserve_insertion_order=false;")

    def step(name, sql):
        t0 = time.time()
        con.execute(sql)
        n = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        print(f"{name}: {n:,} rows ({time.time() - t0:.0f}s)", flush=True)

    # PubChem subset: compounds with >= min_pmid literature references (CID-PMID). The full
    # PubChem (114M in mass range) is neither needed nor tractable here (decision 2026-11-14).
    # Each gz file is streamed with pyarrow and filtered to the kept CIDs chunk by chunk, so
    # memory stays small. (DuckDB joins against gz CSVs ran out of memory twice.)
    keep = pq.read_table(args.pmid).to_pandas()
    keep = keep[keep.n_pmid >= args.min_pmid]
    kc = pa.array(np.sort(keep.cid.to_numpy()))
    print(f"keep: {len(keep):,} CIDs", flush=True)
    i64, st = pa.int64(), pa.string()
    t0 = time.time()
    mass = _filter_gz(
        pc / "CID-Mass.gz",
        ["cid", "formula", "mass", "exact"],
        {"cid": i64, "formula": st, "mass": pa.float64(), "exact": pa.float64()},
        kc,
    )
    mass = mass.select(["cid", "formula", "mass"]).to_pandas()
    mass = mass[
        mass.mass.between(args.mass_min, args.mass_max)
        & mass.formula.str.fullmatch(ELEMENT_RE)
        & mass.formula.str.contains(HAS_CARBON_RE)
    ]
    mass = mass.merge(keep, on="cid")
    print(f"pc_mass: {len(mass):,} ({time.time() - t0:.0f}s)", flush=True)
    kc = pa.array(np.sort(mass.cid.to_numpy()))
    key = _filter_gz(
        pc / "CID-InChI-Key.gz",
        ["cid", "inchi", "inchikey"],
        {"cid": i64, "inchi": st, "inchikey": st},
        kc,
        post=lambda t: t.filter(pc_.invert(pc_.match_substring(t["inchi"], "/i"))),
    )
    key = pa.table({"cid": key["cid"], "ik14": pc_.utf8_slice_codeunits(key["inchikey"], 0, 14)})
    print(f"pc_key: {key.num_rows:,} ({time.time() - t0:.0f}s)", flush=True)
    smi = _filter_gz(
        pc / "CID-SMILES.gz",
        ["cid", "smiles"],
        {"cid": i64, "smiles": st},
        kc,
        post=lambda t: t.filter(pc_.invert(pc_.match_substring(t["smiles"], "."))),
    )
    print(f"pc_smi: {smi.num_rows:,} ({time.time() - t0:.0f}s)", flush=True)
    con.register("pc_mass", mass)
    con.register("pc_key", key)
    con.register("pc_smi", smi)
    step(
        "pc",
        """
        CREATE TEMP TABLE pc AS
        SELECT k.ik14, min(k.cid) AS cid, count(*) AS n_cids, max(m.n_pmid) AS n_pmid,
               arg_min(s.smiles, k.cid) AS smiles, arg_min(m.formula, k.cid) AS formula,
               arg_min(m.mass, k.cid) AS mass
        FROM pc_key k JOIN pc_smi s USING (cid) JOIN pc_mass m USING (cid)
        GROUP BY k.ik14""",
    )
    step(
        "coco",
        f"""
        CREATE TEMP TABLE coco AS
        SELECT substr(standard_inchi_key, 1, 14) AS ik14,
               arg_min(canonical_smiles, identifier) AS smiles,
               arg_min(molecular_formula, identifier) AS formula,
               arg_min(exact_molecular_weight::DOUBLE, identifier) AS mass,
               max(np_likeness::DOUBLE) AS coconut_np
        FROM read_csv('{args.coconut}', header=true, all_varchar=true)
        WHERE standard_inchi_key IS NOT NULL
          AND NOT contains(canonical_smiles, '.')
          AND exact_molecular_weight::DOUBLE BETWEEN {args.mass_min} AND {args.mass_max}
          AND regexp_full_match(molecular_formula, '{ELEMENT_RE}')
          AND regexp_matches(molecular_formula, '{HAS_CARBON_RE}')
        GROUP BY 1""",
    )
    # Train structures: standard IK14 column + our RDKit mass/formula. No element filter, because
    # these are known answers (class-1 safety net).
    step(
        "trn",
        f"""
        CREATE TEMP TABLE trn AS
        SELECT t.inchikey14 AS ik14, arg_min(t.normalized_smiles, t.normalized_smiles) AS smiles,
               any_value(i.formula) AS formula, any_value(i.mass) AS mass
        FROM (SELECT DISTINCT inchikey14, normalized_smiles
              FROM read_parquet('{args.train}')) t
        JOIN read_parquet('{args.ik14}') i USING (normalized_smiles)
        GROUP BY 1""",
    )
    step(
        "db",
        """
        CREATE TEMP TABLE db AS
        SELECT ik14,
               coalesce(pc.smiles, coco.smiles, trn.smiles) AS smiles,
               coalesce(pc.formula, coco.formula, trn.formula) AS formula,
               coalesce(pc.mass, coco.mass, trn.mass) AS mass,
               pc.cid, coalesce(pc.n_cids, 0) AS n_cids, coalesce(pc.n_pmid, 0) AS n_pmid,
               pc.ik14 IS NOT NULL AS in_pubchem,
               coco.ik14 IS NOT NULL AS in_coconut,
               trn.ik14 IS NOT NULL AS in_train,
               coco.coconut_np
        FROM pc FULL OUTER JOIN coco USING (ik14) FULL OUTER JOIN trn USING (ik14)""",
    )
    t0 = time.time()
    con.execute(f"""
        COPY (SELECT * FROM db ORDER BY mass)
        TO '{out}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {args.row_group})""")
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f}s)")
    print(
        con.sql("""SELECT sum(in_pubchem::INT) pubchem, sum(in_coconut::INT) coconut,
        sum(in_train::INT) train, sum((in_coconut AND NOT in_pubchem)::INT) coconut_only,
        sum((in_train AND NOT in_pubchem AND NOT in_coconut)::INT) train_only FROM db""")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubchem", default="data/external/pubchem")
    ap.add_argument("--coconut", default="data/external/coconut/coconut_csv-11-2026.csv")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--pmid", default="artifacts/pubchem/pmid_cids.parquet")
    ap.add_argument("--min-pmid", type=int, default=1)
    ap.add_argument("--out", default="artifacts/db/candidates.parquet")
    ap.add_argument("--tmp", default="artifacts/duckdb_tmp")
    ap.add_argument("--mass-min", type=float, default=140.0)
    ap.add_argument("--mass-max", type=float, default=1200.0)
    ap.add_argument("--row-group", type=int, default=65_536)
    ap.add_argument("--memory", default="5GB")
    ap.add_argument("--threads", type=int, default=4)
    build(ap.parse_args())


if __name__ == "__main__":
    main()

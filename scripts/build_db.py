"""Build the candidate DB: PubChem + COCONUT + train structures, deduplicated by InChIKey14.

    python scripts/build_db.py            # -> artifacts/db/candidates.parquet (mass-sorted)

Inputs (downloaded once, see meta/phase2_notes in EXPERIMENTS.md):
  data/external/pubchem/CID-Mass.gz        cid \\t formula \\t monoisotopic mass \\t exact mass
  data/external/pubchem/CID-InChI-Key.gz   cid \\t InChI \\t InChIKey
  data/external/pubchem/CID-SMILES.gz      cid \\t SMILES
  data/external/coconut/coconut_csv-11-2026.csv
  data/raw/train.parquet + artifacts/train_ik14.parquet

Filters: monoisotopic mass in [140, 1200], elements in {C,H,N,O,P,S,F,Cl,Br,I} with at least one
C, no net charge in the formula, no '.' (multi-component) in the SMILES, and no isotope layer in
the InChI. Deduplication is by *standard* InChIKey14. That's cheap and needs no RDKit. The
metric-exact IK14 (tautomer-canonical) is computed only for final guesses, in casmi.chem.

Output columns: ik14, smiles, formula, mass, cid (min PubChem CID or null), n_cids,
in_pubchem, in_coconut, in_train, coconut_np (COCONUT NP-likeness or null).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

ELEMENT_RE = r"^(C|H|N|O|P|S|F|Cl|Br|I|[0-9])+$"
HAS_CARBON_RE = r"C([^l]|$)"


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

    tsv = "delim='\\t', header=false, quote='', escape='', parallel=false"
    step(
        "pc_mass",
        f"""
        CREATE TEMP TABLE pc_mass AS
        SELECT cid, formula, mono AS mass FROM read_csv('{pc}/CID-Mass.gz', {tsv},
            columns={{'cid':'BIGINT','formula':'VARCHAR','mono':'DOUBLE','exact':'DOUBLE'}})
        WHERE mono BETWEEN {args.mass_min} AND {args.mass_max}
          AND regexp_full_match(formula, '{ELEMENT_RE}')
          AND regexp_matches(formula, '{HAS_CARBON_RE}')""",
    )
    step(
        "pc_key",
        f"""
        CREATE TEMP TABLE pc_key AS
        SELECT p.cid, substr(k.inchikey, 1, 14) AS ik14
        FROM read_csv('{pc}/CID-InChI-Key.gz', {tsv},
            columns={{'cid':'BIGINT','inchi':'VARCHAR','inchikey':'VARCHAR'}}) k
        JOIN pc_mass p USING (cid)
        WHERE NOT contains(k.inchi, '/i')""",
    )
    step(
        "pc",
        f"""
        CREATE TEMP TABLE pc AS
        SELECT k.ik14, min(k.cid) AS cid, count(*) AS n_cids,
               arg_min(s.smiles, k.cid) AS smiles,
               arg_min(m.formula, k.cid) AS formula, arg_min(m.mass, k.cid) AS mass
        FROM pc_key k
        JOIN read_csv('{pc}/CID-SMILES.gz', {tsv},
            columns={{'cid':'BIGINT','smiles':'VARCHAR'}}) s USING (cid)
        JOIN pc_mass m USING (cid)
        WHERE NOT contains(s.smiles, '.')
        GROUP BY k.ik14""",
    )
    con.execute("DROP TABLE pc_mass; DROP TABLE pc_key;")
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
               pc.cid, coalesce(pc.n_cids, 0) AS n_cids,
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
    ap.add_argument("--out", default="artifacts/db/candidates.parquet")
    ap.add_argument("--tmp", default="artifacts/duckdb_tmp")
    ap.add_argument("--mass-min", type=float, default=140.0)
    ap.add_argument("--mass-max", type=float, default=1200.0)
    ap.add_argument("--row-group", type=int, default=65_536)
    ap.add_argument("--memory", default="6GB")
    ap.add_argument("--threads", type=int, default=8)
    build(ap.parse_args())


if __name__ == "__main__":
    main()

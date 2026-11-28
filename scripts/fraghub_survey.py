"""What does FragHub (v13, March 2026, CC BY 4.0; organisers' listed resource) add to our libraries?
Streams the CSV zips in data/external/fraghub (no extraction), counts spectra / structures by source
file and polarity, and compares standard IK14 (InChIKey first block) with train and our external
libraries (MassBank, GNPS ext). Writes the per-spectrum metadata (no peaks) for later builds.

    python scripts/fraghub_survey.py
"""
from __future__ import annotations
import zipfile
import pandas as pd
import pyarrow.parquet as pq

COLS = ["FILENAME", "PREDICTED", "INCHIKEY", "SMILES", "IONMODE", "INSTRUMENTTYPE", "PRECURSORTYPE",
        "PRECURSORMZ", "COLLISIONENERGY", "NUM PEAKS", "NPCLASS_PATHWAY"]


def main() -> None:
    parts = []
    for z in ["NEG_LC_Mars2026_csv", "POS_LC_Mars2026_csv"]:
        f = zipfile.ZipFile(f"data/external/fraghub/{z}.zip").open(f"{z}.csv")
        for ch in pd.read_csv(f, sep="\t", usecols=COLS, chunksize=200_000, low_memory=False):
            parts.append(ch)
        print(z, sum(len(p) for p in parts), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d["sik"] = d.INCHIKEY.astype(str).str[:14]
    d = d[d.sik.str.len() == 14]
    d.to_parquet("artifacts/fraghub_meta.parquet", index=False)
    tr = set(pq.read_table("data/raw/train.parquet", columns=["inchikey"]).column(0).to_pandas().str[:14])
    ext = set()
    for lib in ["massbank", "gnps"]:
        ext |= set(pd.read_parquet(f"artifacts/library_ext_{lib}/structures.parquet").std_ik14)
    d["in_train"], d["in_ext"] = d.sik.isin(tr), d.sik.isin(ext)
    d["new"] = ~(d.in_train | d.in_ext)
    exp = d[~d.PREDICTED.astype(bool)]
    print(f"\nspectra {len(d):,} (experimental {len(exp):,}); structures {d.sik.nunique():,} "
          f"(experimental {exp.sik.nunique():,})")
    print(f"experimental structures not in train: {exp[~exp.in_train].sik.nunique():,}; "
          f"not in train or ext libs: {exp[exp.new].sik.nunique():,} ({exp.new.sum():,} spectra)")
    pd.set_option("display.width", 200)
    g = exp.groupby("FILENAME").agg(spectra=("sik", "size"), structures=("sik", "nunique"),
                                    new_structures=("sik", lambda s: s[exp.loc[s.index, "new"]].nunique()))
    print("\nby source file (experimental):"); print(g.sort_values("new_structures", ascending=False).head(25).to_string())
    n = exp[exp.new]
    print("\nnew structures by instrument type (spectra):"); print(n.INSTRUMENTTYPE.value_counts().head(10).to_string())
    print("\nnew structures by NP pathway:"); print(n.drop_duplicates("sik").NPCLASS_PATHWAY.value_counts().head(10).to_string())
    test_add = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
    print(f"\nnew spectra with a test adduct: {n.PRECURSORTYPE.isin(test_add).mean():.1%}")


if __name__ == "__main__":
    main()

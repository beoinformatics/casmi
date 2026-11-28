"""FragHub CSV rows (data/external/fraghub, CC BY 4.0) -> MGF for scripts/build_external_library.py.
Keeps rows whose InChIKey is in --keys (default: single-component structures new vs train and our
MassBank/GNPS libraries, build/fraghub_gnps_new_single.parquet from the survey). The adduct goes at
the end of NAME, where the builder's parser reads it.

    python scripts/fraghub_to_mgf.py --out data/external/fraghub/fraghub_new.mgf
"""
from __future__ import annotations
import argparse
import zipfile
import pandas as pd

COLS = ["FILENAME", "SPECTRUMID", "NAME", "SMILES", "INCHIKEY", "PRECURSORMZ", "PRECURSORTYPE",
        "IONMODE", "INSTRUMENTTYPE", "COLLISIONENERGY", "PEAKS_LIST"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="build/fraghub_gnps_new_single.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keys = set(pd.read_parquet(a.keys).INCHIKEY)
    n = 0
    with open(a.out, "w") as out:
        for z in ["NEG_LC_Mars2026_csv", "POS_LC_Mars2026_csv"]:
            f = zipfile.ZipFile(f"data/external/fraghub/{z}.zip").open(f"{z}.csv")
            for ch in pd.read_csv(f, sep="\t", usecols=COLS, chunksize=100_000, low_memory=False):
                ch = ch[ch.INCHIKEY.isin(keys) & (ch.SMILES.astype(str) != "NOT FOUND")]
                for r in ch.itertuples(index=False):
                    pk = [p.split() for p in str(r.PEAKS_LIST).split(";") if p.strip()]
                    if not pk:
                        continue
                    mode = "Negative" if str(r.IONMODE).lower().startswith("neg") else "Positive"
                    name = str(r.NAME).replace("\n", " ")
                    out.write(f"BEGIN IONS\nPEPMASS={r.PRECURSORMZ}\nCHARGE={'-1' if mode == 'Negative' else '1'}\n"
                              f"MSLEVEL=2\nSOURCE_INSTRUMENT={r.INSTRUMENTTYPE}\nIONMODE={mode}\n"
                              f"NAME={name} {r.PRECURSORTYPE}\nSMILES={r.SMILES}\nLIBRARYQUALITY=1\n"
                              f"SPECTRUMID=FH:{r.FILENAME}:{r.SPECTRUMID}\n")
                    out.write("".join(f"{p[0]}\t{p[1]}\n" for p in pk if len(p) == 2))
                    out.write("END IONS\n\n")
                    n += 1
            print(z, n, flush=True)
    print(f"{n:,} spectra -> {a.out}")


if __name__ == "__main__":
    main()

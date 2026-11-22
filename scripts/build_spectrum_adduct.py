"""Adduct code and instrument family code per library row (casmi.models.fragapp.ADDUCT_CODE,
INST_CODE; adduct -1 = not a test adduct, e.g. dimers), so the curve trainer can give the model
the adduct and instrument and drop dimers without rewriting the event files (user, 2026-11-22).

  python scripts/build_spectrum_adduct.py   # -> artifacts/spectrum_adduct.parquet
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.candidates.library import SpectralLibrary
from casmi.models.featurize import instrument_family
from casmi.models.fragapp import ADDUCT_CODE, INST_CODE


def main() -> None:
    lib = SpectralLibrary("artifacts/library")
    code = lib.meta.adduct.map(ADDUCT_CODE).fillna(-1).to_numpy(np.int8)
    inst = pd.read_parquet("artifacts/ce_inst_cache.parquet", columns=["instrument"]).instrument
    fam = inst.map(instrument_family).map(INST_CODE).to_numpy(np.int8)
    assert len(fam) == len(code)
    pd.DataFrame({"adduct": code, "inst": fam}).to_parquet("artifacts/spectrum_adduct.parquet")
    print("instrument families:", dict(zip(*np.unique(fam, return_counts=True), strict=True)))
    u, c = np.unique(code, return_counts=True)
    print(f"{len(code)} rows; per code: {dict(zip(u.tolist(), c.tolist(), strict=True))}")


if __name__ == "__main__":
    main()

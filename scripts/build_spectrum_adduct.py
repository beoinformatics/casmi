"""Adduct code per library row (casmi.models.fragapp.ADDUCT_CODE; -1 = not a test adduct, e.g.
dimers), so the curve trainer can give the model the adduct and drop dimers without rewriting
the event files (user, 2026-11-22).

  python scripts/build_spectrum_adduct.py   # -> artifacts/spectrum_adduct.parquet
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.candidates.library import SpectralLibrary
from casmi.models.fragapp import ADDUCT_CODE


def main() -> None:
    lib = SpectralLibrary("artifacts/library")
    code = lib.meta.adduct.map(ADDUCT_CODE).fillna(-1).to_numpy(np.int8)
    pd.DataFrame({"adduct": code}).to_parquet("artifacts/spectrum_adduct.parquet")
    u, c = np.unique(code, return_counts=True)
    print(f"{len(code)} rows; per code: {dict(zip(u.tolist(), c.tolist(), strict=True))}")


if __name__ == "__main__":
    main()

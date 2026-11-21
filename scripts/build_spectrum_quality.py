"""Per-spectrum quality flags for the training library -> artifacts/spectrum_quality.parquet
(row-aligned with artifacts/library): low_precision (m/z to 1-2 decimals), low_signal
(noise-dominated, casmi.io.low_signal), ce_steps (number of collision energies; > 1 = stepped
merge), usable = not low_precision and not low_signal. Excluded from training and scoring of new
models (decisions 2026-11-21).

  python scripts/build_spectrum_quality.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from casmi.candidates.library import SpectralLibrary
from casmi.io import low_precision, low_signal


def main() -> None:
    t0 = time.time()
    lib = SpectralLibrary("artifacts/library")
    n = lib.n_main
    lp = np.zeros(n, bool)
    ls = np.zeros(n, bool)
    for r in range(n):
        mz, it = lib.spectrum(r)
        lp[r] = low_precision(mz)
        ls[r] = low_signal(np.asarray(it, float) ** 2)  # library intensities are square roots
        if r % 500_000 == 0:
            print(f"  {r}/{n}, {time.time() - t0:.0f} s", flush=True)
    steps = pd.read_parquet("artifacts/ce_steps.parquet").ce_steps.to_numpy()[:n]
    d = pd.DataFrame({"low_precision": lp, "low_signal": ls, "ce_steps": steps})
    d["usable"] = ~d.low_precision & ~d.low_signal
    d.to_parquet("artifacts/spectrum_quality.parquet")
    src = lib.meta.ingest_lib.to_numpy()[:n]
    print(d.assign(src=src).groupby("src")[["low_precision", "low_signal"]].mean().round(4))
    print(
        f"usable {d.usable.mean():.4f}; single energy {(d.ce_steps <= 1).mean():.4f}; "
        f"{time.time() - t0:.0f} s"
    )


if __name__ == "__main__":
    main()

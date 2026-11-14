"""Build the analog-propagation index (sparse fragment + neutral-loss vectors).

python scripts/build_analog_index.py    # -> artifacts/analog/{frag,nl}.npz, rows.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from casmi.candidates.analog import AnalogConfig, build_index, save_index
from casmi.candidates.library import SpectralLibrary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--out", default="artifacts/analog")
    args = ap.parse_args()
    t0 = time.time()
    cfg = AnalogConfig()
    lib = SpectralLibrary(args.library)
    idx = build_index(lib, cfg)
    save_index(idx, args.out)
    (Path(args.out) / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    print(
        f"{len(idx['rows']):,} spectra, frag nnz {idx['frag'].nnz:,}, nl nnz {idx['nl'].nnz:,}"
        f" ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()

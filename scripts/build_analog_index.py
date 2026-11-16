"""Build the analog-propagation index (sparse fragment + neutral-loss vectors).

python scripts/build_analog_index.py    # -> artifacts/analog/{frag,nl}.npz, rows.parquet
python scripts/build_analog_index.py --extra artifacts/library_ext_massbank \
    artifacts/library_ext_gnps --out artifacts/analog_ext   # train + external libraries

The index stores library row ids, so it must be used with a SpectralLibrary of the same layout
(same --extra dirs in the same order); layout.json records the row counts for that check.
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
    ap.add_argument("--extra", nargs="*", default=[], help="external library dirs, in order")
    ap.add_argument("--max-per-struct", type=int, default=AnalogConfig.max_per_struct)
    args = ap.parse_args()
    t0 = time.time()
    cfg = AnalogConfig(max_per_struct=args.max_per_struct)
    lib = SpectralLibrary(args.library, extra=tuple(args.extra))
    idx = build_index(lib, cfg)
    save_index(idx, args.out)
    (Path(args.out) / "config.json").write_text(
        json.dumps({**cfg.to_dict(), "library": args.library, "extra": args.extra}, indent=2)
    )
    print(
        f"{len(idx['rows']):,} spectra, frag nnz {idx['frag'].nnz:,}, nl nnz {idx['nl'].nnz:,}"
        f" ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()

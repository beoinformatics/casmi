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
    ap.add_argument(
        "--ce-inst",
        action="store_true",
        help="store collision energy and instrument family per index row (comparability "
        "weights); train rows from artifacts/ce_inst_cache.parquet, external rows from their meta",
    )
    ap.add_argument("--train", default="data/raw/train.parquet")
    args = ap.parse_args()
    t0 = time.time()
    cfg = AnalogConfig(max_per_struct=args.max_per_struct)
    lib = SpectralLibrary(args.library, extra=tuple(args.extra))
    ce = fam = None
    if args.ce_inst:
        import numpy as np
        import pandas as pd

        from casmi.candidates.learned import ce_instrument_columns
        from casmi.models.featurize import instrument_family

        ce_main, inst_main = ce_instrument_columns(args.train)
        ces, fams = [np.asarray(ce_main, np.float32)], [[instrument_family(x) for x in inst_main]]
        for x in args.extra:
            m = pd.read_parquet(Path(x) / "meta.parquet", columns=["instrument", "ce_ev"])
            ces.append(m.ce_ev.fillna(-1).to_numpy(np.float32))
            fams.append([instrument_family(x) for x in m.instrument.to_numpy()])
        ce, fam = np.concatenate(ces), np.concatenate([np.asarray(f, dtype=object) for f in fams])
        assert len(ce) == len(lib.meta), (len(ce), len(lib.meta))
    idx = build_index(lib, cfg, ce=ce, fam=fam)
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

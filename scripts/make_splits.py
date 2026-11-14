"""Build validation splits -> artifacts/splits/{structures,row_assign}.parquet + info.json.

python scripts/make_splits.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from casmi import splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--out", default="artifacts/splits")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cfg = splits.SplitConfig(seed=args.seed)
    rows = splits.load_rows(args.train, args.ik14)
    struct, assign, info = splits.make_splits(rows, cfg)
    leak = splits.leakage_report(rows, assign)
    info["leakage"] = leak
    info["config_hash"] = hashlib.sha1(
        json.dumps(asdict(cfg), sort_keys=True).encode()
    ).hexdigest()[:10]
    info["counts"] = {
        name: {
            "structures": int((struct.split == name).sum()),
            "query_spectra": int(
                (assign.is_query & (assign.split == splits.SPLIT_CODES[name])).sum()
            ),
            "reference_spectra": int(
                (~assign.is_query & (assign.split == splits.SPLIT_CODES[name])).sum()
            ),
        }
        for name in splits.VAL_SPLITS
    }
    info["train_rows"] = int((assign.split == 0).sum())
    info["junk_rows"] = int(assign.junk.sum())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    struct.to_parquet(out / "structures.parquet", index=False)
    assign.to_parquet(out / "row_assign.parquet", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print(f"done in {time.time() - t0:.0f}s")
    assert leak["val_ik14_in_train"] == 0 and leak["query_rows_in_train_split"] == 0


if __name__ == "__main__":
    main()

"""Instrument family per query spectrum of the gate's query cache (artifacts/cmp/count_queries.pkl
keeps only m/z, intensities, precursor, polarity and energy): {qid: [family, ...]} in the cache's
spectrum order, rebuilt from the same library rows (count_model.load_queries), checked against
the cached precursors.

  python scripts/build_query_instruments.py   # -> artifacts/cmp/count_query_instruments.pkl
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.models.featurize import instrument_family  # noqa: E402


def main() -> None:
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    sd = Path("artifacts/splits")
    qs = {
        q.qid: q
        for q in build_queries(
            rows,
            pd.read_parquet(sd / "row_assign.parquet"),
            pd.read_parquet(sd / "structures.parquet"),
        )
        if q.qid in Q
    }
    inst = pd.read_parquet("artifacts/ce_inst_cache.parquet", columns=["instrument"]).instrument
    out, bad = {}, 0
    for qid, (spectra, _) in Q.items():
        q = qs[qid]
        if len(q.rows) != len(spectra) or not np.allclose(
            [s[2] for s in spectra], list(q.precursor_mz)
        ):
            bad += 1
            continue
        out[qid] = [instrument_family(inst.iat[r]) for r in q.rows]
    pickle.dump(out, open("artifacts/cmp/count_query_instruments.pkl", "wb"))
    fam = pd.Series([f for v in out.values() for f in v]).value_counts().to_dict()
    print(f"{len(out)} queries ({bad} not matched); spectra per family: {fam}")


if __name__ == "__main__":
    main()

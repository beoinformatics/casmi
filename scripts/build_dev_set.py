"""Gate-identical dev set (user, 2026-11-24: the yardstick used during development must predict
the gate, and the gate predicts the LB).

Same construction as the within-formula gate (count_model.py on the peak-fragment D windows):
the pipeline's scored DB windows (evaluate.py with diag_windows; pool train | COCONUT,
condition c2) restricted to the truth's formula; the query cache (all query spectra of each
structure, count_model.load_queries) and the instrument family per query spectrum
(build_query_instruments.py logic). Only the split differs: np_tune, which may be used for
decisions and tuning.

    python scripts/build_dev_set.py --windows artifacts/cmp/peakatom_D_np_tune.parquet \
        --prefix artifacts/cmp/dev_np_tune
    -> <prefix>_var.parquet, <prefix>_queries.pkl, <prefix>_instruments.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from count_model import load_queries  # noqa: E402
from evaluate import build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.models.featurize import instrument_family  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="artifacts/cmp/peakatom_D_np_tune.parquet")
    ap.add_argument("--prefix", default="artifacts/cmp/dev_np_tune")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--ce-cache", default="artifacts/ce_inst_cache.parquet")
    a = ap.parse_args()
    cols = ["qid", "split", "ik14", "formula", "sim", "sim_tt", "sim_pf", "is_answer"]
    w = pd.read_parquet(a.windows, columns=cols)
    af = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(af)].drop_duplicates(["qid", "ik14"])  # as count_model.main
    qids = list(af.index)
    w.to_parquet(f"{a.prefix}_var.parquet", index=False)
    print(
        f"{len(qids)} queries, {len(w)} within-formula candidates "
        f"(median {w.groupby('qid').size().median():.0f} per query)",
        flush=True,
    )

    args = argparse.Namespace(query_cache=f"{a.prefix}_queries.pkl", db=a.db, ce_cache=a.ce_cache)
    Q = load_queries(args, w, qids)
    # instruments per query spectrum, in the cache's order (build_query_instruments.py)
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
    inst = pd.read_parquet(a.ce_cache, columns=["instrument"]).instrument
    out, bad = {}, 0
    for qid, (spectra, _) in Q.items():
        q = qs[qid]
        if len(q.rows) != len(spectra) or not np.allclose(
            [s[2] for s in spectra], list(q.precursor_mz)
        ):
            bad += 1
            continue
        out[qid] = [instrument_family(inst.iat[r]) for r in q.rows]
    pickle.dump(out, open(f"{a.prefix}_instruments.pkl", "wb"))
    fam = pd.Series([f for v in out.values() for f in v]).value_counts().to_dict()
    print(f"query cache {len(Q)} queries; instruments {len(out)} ({bad} unmatched): {fam}")


if __name__ == "__main__":
    main()

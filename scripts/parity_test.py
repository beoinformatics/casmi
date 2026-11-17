"""Inference/validation parity: score the Kaggle pipeline on validation queries written in
test.parquet format and compare with evaluate.py on the same queries.

    # 1. build the test-format file, the answers and the hold-out list (laptop, ~3 min)
    python scripts/parity_test.py build --splits np_holdout nplib_holdout \
        --max-queries-per-split 300 --out artifacts/parity
    # 2. run the pipeline on it (Kaggle CPU via scripts/kaggle_jobs.py, or a pod), cfg =
    #    the submission's cfg + {"holdout_ik14": "artifacts/parity/holdout_ik14.txt"}
    python -m casmi.pipeline --test artifacts/parity/test.parquet --out out/parity_c2.csv --cfg ...
    # 3. score per split and compare with the evaluator's table
    python scripts/parity_test.py score --sub out/parity_c2.csv --parity artifacts/parity \
        --eval artifacts/pod_an2/eval/fusion_pool_mono.json

Why: every submission scored far below validation (001: 0.175 vs 0.53; 009: 0.237 vs documented
nplib c2 0.626). Before blaming the hidden test, the inference path itself (test.parquet decoding,
preprocessing, CE/instrument plumbing, adduct handling, ranking, submission encoding) must be
shown to reproduce the evaluator's numbers on identical queries. The queries are the evaluator's
(scripts/evaluate.py build_queries + the evenly spaced subsample), one test "molecule" per
validation structure with all its query spectra; `holdout_ik14` makes the pipeline apply the
evaluator's c2 masking (library, analog index, depositor flags).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

TEST_COLUMNS = [
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
]


def build(args) -> None:
    from evaluate import build_queries

    from casmi import io, splits

    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    if args.max_queries_per_split:  # identical to evaluate.py
        keep = []
        for split in args.splits:
            qs = [q for q in queries if q.split == split]
            step = max(1, len(qs) // args.max_queries_per_split)
            keep += qs[::step][: args.max_queries_per_split]
        queries = keep
    print(f"{len(queries)} queries, {sum(len(q.rows) for q in queries)} spectra", flush=True)

    all_rows = np.concatenate([q.rows for q in queries])
    t = io.read_rows(args.train, all_rows, TEST_COLUMNS)
    mid = np.concatenate([[q.qid] * len(q.rows) for q in queries])
    t.insert(0, "spectrum_id", [f"{m}_{i}" for i, m in enumerate(mid)])
    t.insert(0, "molecule_id", mid)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t.reset_index(drop=True).to_parquet(out / "test.parquet", index=False)
    pd.DataFrame(
        {
            "molecule_id": [q.qid for q in queries],
            "smiles": [q.smiles for q in queries],
            "split": [q.split for q in queries],
            "ik14": [q.ik14 for q in queries],
            "n_spectra": [len(q.rows) for q in queries],
        }
    ).to_csv(out / "answers.csv", index=False)
    val = sorted(set(rows.ik14[assign.split.to_numpy() != 0]))
    (out / "holdout_ik14.txt").write_text("\n".join(val) + "\n")
    print(
        f"-> {out}/test.parquet ({len(t)} rows, {t.molecule_id.nunique()} molecules), answers.csv,"
        f" holdout_ik14.txt ({len(val)} validation structures)"
    )


def score(args) -> None:
    from casmi import metric

    ans = pd.read_csv(Path(args.parity) / "answers.csv")
    sub = pd.read_csv(args.sub)
    sub = sub[sub.molecule_id.isin(set(ans.molecule_id))]
    print(f"{len(sub)} / {len(ans)} molecules in the submission")
    table = {}
    if args.eval:
        ev = json.loads(Path(args.eval).read_text())
        table = {r["split"]: r for r in ev["table"]}
    for split, a in ans.groupby("split"):
        s = sub[sub.molecule_id.isin(set(a.molecule_id))]
        v = metric.score(a[["molecule_id", "smiles"]], s[["molecule_id", "smiles"]])
        ref = table.get(split, {}).get(args.condition)
        print(
            f"{split:14s} n={len(a):3d}  pipeline {v:.3f}"
            + (f"   evaluator {args.condition} {ref:.3f}   diff {v - ref:+.3f}" if ref else "")
        )
    rr = metric.reciprocal_ranks(ans[["molecule_id", "smiles"]], sub[["molecule_id", "smiles"]])
    pd.DataFrame({"molecule_id": rr.index, "rr": rr.to_numpy()}).merge(ans).to_csv(
        Path(args.sub).with_suffix(".ranks.csv"), index=False
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--splits", nargs="*", default=["np_holdout", "nplib_holdout"])
    b.add_argument("--max-queries-per-split", type=int, default=300)
    b.add_argument("--train", default="data/raw/train.parquet")
    b.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    b.add_argument("--split-dir", default="artifacts/splits")
    b.add_argument("--out", default="artifacts/parity")
    s = sp.add_parser("score")
    s.add_argument("--sub", required=True)
    s.add_argument("--parity", default="artifacts/parity")
    s.add_argument("--eval", default="", help="evaluate.py result json to compare with")
    s.add_argument("--condition", default="c2")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    main()

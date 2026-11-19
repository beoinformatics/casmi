"""Feature rows for the fusion reranker from validation queries.

    python scripts/build_fusion_data.py --splits np_tune e180_holdout --conditions c1 c1s c2 \
        --model artifacts/models/gpu3 --out artifacts/fusion/train.parquet

For every (condition, query) the library mask and DB exclusions are set exactly as in
scripts/evaluate.py, FusionFeaturizer.candidates() is called, and each candidate row gets
label = 1 if its standard IK14 belongs to the answer structure. Queries whose answer is not among
the candidates are kept (they only add negatives; use --drop-unanswerable to skip them).
Rows are saved every 100 queries into ``<out>.parts/`` and concatenated at the end, so a killed
run keeps what it had.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
# pods report 96 CPUs under a ~8-core quota; dozens of torch threads make one process crawl
import os  # noqa: E402

import torch  # noqa: E402
from evaluate import Learned, build_context, build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.fusion import FusionConfig, FusionFeaturizer  # noqa: E402

torch.set_num_threads(min(8, os.cpu_count() or 1))

PROGRESS_EVERY = 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["np_tune", "e180_holdout"])
    ap.add_argument("--conditions", nargs="*", default=["c1", "c1s", "c2"])
    ap.add_argument("--n", type=int, default=0, help="queries per split (0 = all)")
    ap.add_argument("--model", default="artifacts/models/gpu3")
    ap.add_argument("--frag-top-k", type=int, default=20)
    ap.add_argument("--fwd-model", default="", help="cleavage model dir (fwd_cos feature)")
    ap.add_argument("--proton-model", default="", help="casmi.models.proton dir (frag_charge)")
    ap.add_argument("--cleave-model", default="", help="with --proton-model: ffm_* features")
    ap.add_argument("--db-keep", nargs="*", default=[], help="CandidateDB.restrict flags")
    ap.add_argument("--fwd-max-heavy", type=int, default=45)
    ap.add_argument("--analog", default="", help="AnalogIndex dir (adds the an_* features)")
    ap.add_argument("--analog-exact", type=int, default=0, help="modified-cosine re-scored rows")
    ap.add_argument("--generate", action="store_true", help="analog-derived candidates")
    ap.add_argument(
        "--library-extra", nargs="*", default=[], help="external library dirs (as in the pipeline)"
    )
    ap.add_argument("--drop-unanswerable", action="store_true")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--out", default="artifacts/fusion/train.parquet")
    ap.add_argument(
        "--resume", action="store_true", help="keep existing parts and skip their (condition, qid)"
    )
    ap.add_argument("--shard", default="", help="i/n: process queries i::n (parallel shards)")
    args = ap.parse_args()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    rng = np.random.default_rng(0)
    if args.n:
        keep = []
        for split in args.splits:
            qs = [q for q in queries if q.split == split]
            if len(qs) > args.n:
                qs = [qs[i] for i in sorted(rng.choice(len(qs), args.n, replace=False))]
            keep += qs
        queries = keep
    fwd_kw = (
        {
            "fwd_model": args.fwd_model,
            "fwd_weight": 0.15,
            "frag_weight": 0.1,
            "rerank_max_heavy": args.fwd_max_heavy,
            "rerank_adducts": ["[M+H]+", "[M-H]-"],
        }
        if args.fwd_model
        else {}
    )
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        queries = queries[si::sn]
        print(f"shard {si}/{sn}: {len(queries)} queries", flush=True)
        args.out = str(Path(args.out).with_suffix(f".s{si}of{sn}.parquet"))
    if args.proton_model:
        fwd_kw["proton_model"] = args.proton_model
    if args.cleave_model:
        fwd_kw["cleave_model"] = args.cleave_model
    pred = Learned(
        model=args.model,
        library_extra=tuple(args.library_extra),
        **fwd_kw,
        db_keep=tuple(args.db_keep),
    )
    aidx = None
    if args.analog:
        from casmi.candidates.analog import AnalogIndex

        aidx = AnalogIndex(args.analog)
        if aidx.n_lib_rows != len(pred.lib.meta):
            raise SystemExit("analog index / library layout mismatch (same --library-extra?)")
    fcfg = FusionConfig(
        frag_top_k=args.frag_top_k, analog_exact_rows=args.analog_exact, generate=args.generate
    )
    fz = FusionFeaturizer(pred.learned, fcfg, fragment=pred.learned.frag, analog=aidx, ffm=pred.ffm)
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    out = Path(args.out)
    parts_dir = out.with_suffix(".parts")
    done: set[tuple[str, str]] = set()
    if args.resume and parts_dir.exists() and any(parts_dir.glob("part-*.parquet")):
        prev = pd.read_parquet(parts_dir, columns=["condition", "qid"]).drop_duplicates()
        done = set(zip(prev.condition, prev.qid, strict=True))
        print(
            f"resume: {len(done)} (condition, query) pairs already done in {parts_dir}", flush=True
        )
    elif parts_dir.exists():
        for f in parts_dir.glob("part-*.parquet"):
            f.unlink()
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts, n_part = [], len(list(parts_dir.glob("part-*.parquet")))

    def flush():
        nonlocal parts, n_part
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(
                parts_dir / f"part-{n_part:04d}.parquet", index=False
            )
            n_part += 1
            parts = []

    for cond in args.conditions:
        ctx = build_context(cond, rows, assign)
        pred.prepare(ctx)
        if aidx is not None:  # held-out structures' spectra (train and external) may not vote
            public = cond in ("c1", "c1s", "c1x")
            aidx.set_mask(ctx.library, None if public else ctx.extra["val_ik14"])
        t1, n_pos = time.time(), 0
        for i, q in enumerate(queries, 1):
            if (cond, q.qid) in done:
                continue
            spectra = [pred.lib.spectrum(r) for r in q.rows]
            cand = fz.candidates(
                q.precursor_mz,
                q.adducts,
                spectra,
                pred.lib.mode[q.rows],
                pred.ce[q.rows],
                pred.inst[q.rows],
            )
            if not len(cand):
                continue
            # DB rows carry standard IK14s, generated rows the metric IK14
            answer = set(pred.ranker.std_of.get(q.ik14, [])) | {q.ik14}
            label = cand.ik14.isin(answer).to_numpy()
            if args.drop_unanswerable and not label.any():
                continue
            n_pos += int(label.any())
            cand = cand.assign(
                label=label.astype(np.int8), qid=q.qid, split=q.split, condition=cond
            )
            parts.append(cand.drop(columns=["smiles"]))
            if i % 25 == 0:
                flush()  # checkpoint: a killed run loses at most 25 queries (--resume)
            if i % PROGRESS_EVERY == 0:
                el = time.time() - t1
                print(
                    f"  {cond} {i}/{len(queries)} ({el / i:.2f} s/query, answer in window"
                    f" {n_pos}/{i})",
                    flush=True,
                )
        print(f"[{cond}] answer in window for {n_pos}/{len(queries)} queries", flush=True)

    flush()
    df = pd.read_parquet(parts_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(
        f"{len(df)} rows, {df.label.sum()} positives, {df.groupby(['condition', 'qid']).ngroups}"
        f" groups -> {args.out} ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()

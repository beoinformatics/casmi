"""One-pod development run for the ≤ 30 heavy-atom regime (RunPod, jobs in parallel).

    python scripts/runpod_train.py --script scripts/dev_v3.py --out artifacts/models/dev_v3 \
        --upload artifacts/library/... artifacts/splits/... artifacts/packs \
                 artifacts/fragments_small/row_ce.npy --keep

Steps (everything under --out):
  1. corpus: scripts/assign_fragments.py --max-heavy 30, [M±H], many workers
  2. training: several model variants at once on the one GPU (small models)
  3. ranking checks: every variant on the ≤ 30 pack, sharded over processes, merged
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Pods see the host's 96 cores but get a ~8-core quota; torch would start 48 threads per
# process, and 12 such processes ran 1,000x slower than one (2026-11-15). One thread each.
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

VARIANTS = {  # name -> extra trainer flags
    "v3": ["--hidden", "256", "--layers", "4"],
    "v3_h512": ["--hidden", "512", "--layers", "4"],
    "v3_noce": ["--hidden", "256", "--layers", "4", "--no-ce"],
    # v4 (2026-11-16): wider regime (--max-heavy 45, all corpus spectra), bigger model, alone on
    # the GPU (the h512 variant only died in v3 because three loaders shared one pod)
    "v4": ["--hidden", "512", "--layers", "4"],
    "v4_l6": ["--hidden", "512", "--layers", "6"],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], logf: Path) -> None:
    log("+ " + " ".join(cmd))
    with logf.open("w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, env=ENV)
    tail = logf.read_text().strip().split("\n")[-6:]
    for ln in tail:
        if "warning" not in ln.lower():
            print("    " + ln[:200], flush=True)
    if p.returncode:
        raise SystemExit(f"{cmd[1]} failed with {p.returncode}")


def start(jobs: list[tuple[list[str], Path]], threads: int = 1) -> list:
    procs = []
    env = {**ENV, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    for cmd, logf in jobs:
        log("+ " + " ".join(cmd))
        f = logf.open("w")
        procs.append(
            (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, env=env), f, cmd)
        )
    return procs


def wait(procs: list) -> None:
    bad = []
    for p, f, cmd in procs:
        p.wait()
        f.close()
        if p.returncode:
            bad.append(cmd[1:3])
    if bad:
        raise SystemExit(f"failed: {bad}")


def run_parallel(jobs: list[tuple[list[str], Path]], threads: int = 1) -> None:
    wait(start(jobs, threads))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/models/dev_v3")
    ap.add_argument("--corpus", default="artifacts/fragments_small30")
    ap.add_argument("--pack", default="artifacts/packs/small30.parquet")
    ap.add_argument("--ce", default="artifacts/fragments_small/row_ce.npy")
    ap.add_argument("--max-heavy", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-spectra", type=int, default=300000, help="training spectra per variant")
    ap.add_argument("--calib-queries", type=int, default=200, help="queries per split in --calib")
    ap.add_argument("--skip-train", action="store_true", help="use existing <out>/<variant> models")
    ap.add_argument("--skip-check", action="store_true", help="no ranking checks (calib only)")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--assign-workers", type=int, default=16)
    ap.add_argument("--check-shards", type=int, default=5)
    ap.add_argument("--check-n", type=int, default=300, help="queries per split in the checks")
    ap.add_argument("--calib-threads", type=int, default=2)
    ap.add_argument("--decoys", type=int, default=30)
    ap.add_argument(
        "--calib",
        action="store_true",
        help="also run scripts/evaluate.py (learned ranker) with/without the forward rerank on"
        " np_tune c2 and nplib_holdout c2 (needs db, fp, gpu3, rows/ce caches on the pod)",
    )
    ap.add_argument(
        "--calib-fwd-model", default="", help="forward model for --calib (default: first variant)"
    )
    ap.add_argument("--calib-conditions", nargs="*", default=["c2"], help="e.g. c2 c2e")
    ap.add_argument("--train-batch", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if not (Path(args.corpus) / "structures.parquet").exists():
        run(
            [
                py,
                "scripts/assign_fragments.py",
                "--max-heavy",
                str(args.max_heavy),
                "--adducts",
                "[M+H]+",
                "[M-H]-",
                "--per-structure",
                "6",
                "--workers",
                str(args.assign_workers),
                "--out",
                args.corpus,
            ],
            out / "assign.log",
        )

    jobs = []
    for name in [] if args.skip_train else args.variants:
        flags = [f for f in VARIANTS[name] if f != "--no-ce"]
        ce = [] if "--no-ce" in VARIANTS[name] else ["--ce", args.ce]
        cmd = [
            py,
            "scripts/train_cleavage.py",
            "--data",
            args.corpus,
            "--epochs",
            str(args.epochs),
            "--max-spectra",
            str(args.max_spectra),
            "--batch-size",
            str(args.train_batch),
            *flags,
            *ce,
            "--out",
            str(out / name),
        ]
        jobs.append((cmd, out / f"train_{name}.log"))
    if jobs:
        run_parallel(jobs)
        for name in args.variants:
            for ln in (out / f"train_{name}.log").read_text().strip().split("\n")[-3:]:
                print(f"    {name}: {ln[:160]}", flush=True)

    calib_procs = []
    if args.calib:  # alongside the ranking shards: 4 + 5 processes on the ~8-core quota
        fwd_model = args.calib_fwd_model or str(out / args.variants[0])
        base = {"model": "artifacts/models/gpu3", "prior_weight": 0.1}
        gate = {
            "fwd_model": fwd_model,
            "rerank_max_heavy": args.max_heavy,
            "rerank_adducts": ["[M+H]+", "[M-H]-"],
        }
        configs = {
            "base": base,
            "fwd15": {**base, **gate, "fwd_weight": 0.15, "frag_weight": 0.1},
            "fwd30": {**base, **gate, "fwd_weight": 0.3, "frag_weight": 0.2},
            "frag_only": {**base, **gate, "fwd_weight": 0.0, "frag_weight": 0.2},
        }
        jobs = []
        for name, cfg in configs.items():
            jobs.append(
                (
                    [
                        py,
                        "scripts/evaluate.py",
                        "--predictor",
                        "learned",
                        "--cfg",
                        json.dumps(cfg),
                        "--splits",
                        "np_tune",
                        "nplib_holdout",
                        "--conditions",
                        *args.calib_conditions,
                        "--workers",
                        "1",
                        "--max-queries-per-split",
                        str(args.calib_queries),
                        "--tag",
                        f"_calib_{name}",
                    ],
                    out / f"calib_{name}.log",
                )
            )
        calib_procs = start(jobs, args.calib_threads)

    for name in [] if args.skip_check else args.variants:
        shards = []
        for i in range(args.check_shards):
            o = out / f"rank_{name}_{i}.json"
            shards.append(
                (
                    [
                        py,
                        "scripts/cleavage_rank_check.py",
                        "--model",
                        str(out / name),
                        "--pack",
                        args.pack,
                        "--splits",
                        "np_tune",
                        "nplib_holdout",
                        "e180_holdout",
                        "--max-heavy",
                        str(args.max_heavy),
                        "--decoys",
                        str(args.decoys),
                        "--n",
                        str(max(1, args.check_n // args.check_shards)),
                        "--shard",
                        f"{i}/{args.check_shards}",
                        "--out",
                        str(o),
                    ],
                    out / f"rank_{name}_{i}.log",
                )
            )
        run_parallel(shards)
        run(
            [
                py,
                "scripts/cleavage_rank_check.py",
                "--merge",
                *[str(out / f"rank_{name}_{i}.json") for i in range(args.check_shards)],
                "--out",
                str(out / f"rank_check_{name}.json"),
            ],
            out / f"rank_check_{name}.log",
        )
        print(f"==== {name}", flush=True)
        print((out / f"rank_check_{name}.log").read_text()[-2500:], flush=True)
    if args.calib:
        wait(calib_procs)
        for name in configs:
            txt = (out / f"calib_{name}.log").read_text()
            lines = [ln for ln in txt.split("\n") if ln.startswith(("[c", "   np_tune", "nplib"))]
            print(f"==== calib {name}: " + " | ".join(ln.strip() for ln in lines[-6:]), flush=True)
        for f in Path("artifacts/eval").glob("learned_calib_*.json"):
            (out / f.name).write_bytes(f.read_bytes())
    print("done in dev_v3", flush=True)


if __name__ == "__main__":
    main()

"""Run staged job lists on a pod: each stage is a JSON object {"parallel": N, "jobs": [argv, ...]};
stages run in order, the jobs of a stage N at a time (shards). Thin wrapper over pod_jobs.py.

    python scripts/pod_pipeline.py --stages artifacts/pod_fus/stages.json --out artifacts/pod_fus
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True)
    ap.add_argument("--out", default="artifacts/pod_pipeline")
    ap.add_argument("--threads", type=int, default=2, help="OMP threads per job")
    args = ap.parse_args()
    stages = json.loads(Path(args.stages).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, st in enumerate(stages):
        jobs_f = out / f"stage_{i}.json"
        jobs_f.write_text(json.dumps(st["jobs"]))
        n = int(st.get("parallel", 1))
        print(
            f"[{time.strftime('%H:%M:%S')}] stage {i}: {len(st['jobs'])} jobs, parallel {n}",
            flush=True,
        )
        r = subprocess.run(
            [
                sys.executable,
                "scripts/pod_jobs.py",
                "--jobs-file",
                str(jobs_f),
                "--parallel",
                str(n),
                "--threads",
                str(args.threads if n > 1 else max(args.threads, os.cpu_count() or 2)),
                "--out",
                str(out / f"stage_{i}"),
                "--tail",
                "8",
            ]
        )
        if r.returncode:
            print(f"stage {i} runner exit {r.returncode}", flush=True)
        if st.get("stop_on_failure") and r.returncode:
            break
    print(f"pipeline done in {time.time() - t0:.0f}s", flush=True)
    print("STOPPED", flush=True)


if __name__ == "__main__":
    main()

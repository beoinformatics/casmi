"""Run a list of repo commands sequentially on a pod (via scripts/runpod_train.py --script).

    python scripts/runpod_train.py --script scripts/pod_jobs.py --out artifacts/eval \
        --script-args "--jobs '<json list of argv lists>'" --upload ...

Each job is an argv list (python is prepended when the first element ends with .py). Every job
gets OMP/MKL threads = --threads (pods report 96 CPUs under a ~8-core quota). Logs go to
<out>/job_<i>.log; the driver prints each job's last lines, and "done in pod_jobs" at the end so
runpod_train.py knows the run finished. Everything written under --out is downloaded.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_parallel(jobs, out: Path, env: dict, n: int, tail: int) -> None:
    """Run ``jobs`` with at most ``n`` at a time (each gets OMP threads from ``env``)."""
    pending = list(enumerate(jobs))
    running: dict[int, tuple[subprocess.Popen, float, Path]] = {}
    failed = []
    while pending or running:
        while pending and len(running) < n:
            i, argv = pending.pop(0)
            if argv and str(argv[0]).endswith(".py"):
                argv = [sys.executable, *argv]
            logf = out / f"job_{i}.log"
            log(f"job {i}: " + " ".join(map(str, argv))[:300])
            f = logf.open("w")
            p = subprocess.Popen(list(map(str, argv)), stdout=f, stderr=subprocess.STDOUT, env=env)
            running[i] = (p, time.time(), logf)
        time.sleep(5)
        for i in list(running):
            p, t0, logf = running[i]
            if p.poll() is None:
                continue
            del running[i]
            lines = [ln for ln in logf.read_text().split("\n") if ln.strip() and "arning" not in ln]
            for ln in lines[-tail:]:
                print("    " + ln[:220], flush=True)
            log(f"job {i} exit {p.returncode} in {time.time() - t0:.0f}s")
            if p.returncode:
                failed.append(i)
    log(f"done in pod_jobs ({len(jobs) - len(failed)}/{len(jobs)} ok; failed: {failed})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/pod_jobs")
    ap.add_argument("--jobs", default="", help="JSON list of argv lists")
    ap.add_argument("--jobs-file", default="", help="file with the JSON list (no shell quoting)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tail", type=int, default=12, help="log lines to echo per job")
    ap.add_argument(
        "--parallel", type=int, default=1, help="run this many jobs at once (shards; 1 = in order)"
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    jobs = json.loads(Path(args.jobs_file).read_text() if args.jobs_file else args.jobs)
    failed = []
    if args.parallel > 1:
        run_parallel(jobs, out, env, args.parallel, args.tail)
        return
    for i, argv in enumerate(jobs):
        if argv and str(argv[0]).endswith(".py"):
            argv = [sys.executable, *argv]
        logf = out / f"job_{i}.log"
        log(f"job {i}: " + " ".join(map(str, argv))[:300])
        t0 = time.time()
        with logf.open("w") as f:
            p = subprocess.run(list(map(str, argv)), stdout=f, stderr=subprocess.STDOUT, env=env)
        lines = [ln for ln in logf.read_text().split("\n") if ln.strip() and "arning" not in ln]
        for ln in lines[-args.tail :]:
            print("    " + ln[:220], flush=True)
        log(f"job {i} exit {p.returncode} in {time.time() - t0:.0f}s")
        if p.returncode:
            failed.append(i)
    log(f"done in pod_jobs ({len(jobs) - len(failed)}/{len(jobs)} ok; failed: {failed})")


if __name__ == "__main__":
    main()

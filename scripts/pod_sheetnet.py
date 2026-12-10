"""On a RunPod pod with the network volume: complete the sheet table from the parts already on
the volume (parts built by the CPU pods under artifacts/sheets_pod*/parts; missing parts are
built here, 822k structures at ~100 cores), finalize it, then train SheetNet. A file lock on
the volume lets a second pod wait for the first one's table instead of building its own.

    python scripts/pod_sheetnet.py --out artifacts/models/sheetnet_v1/model.pt <train_sheetnet args>
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SHEETS = Path("artifacts/sheets")
N_PARTS, CHUNK = 42, 20000


def complete_table() -> None:
    done, lock = SHEETS / ".done", SHEETS / ".building"
    if done.exists():
        print("sheets table present", flush=True)
        return
    if lock.exists():
        print("another pod is building the table; waiting", flush=True)
        while not done.exists():
            time.sleep(30)
        return
    (SHEETS / "parts").mkdir(parents=True, exist_ok=True)
    lock.touch()
    try:
        for d in sorted(Path("artifacts").glob("sheets_pod*/parts")):
            for f in d.glob("part_*.parquet"):
                dst = SHEETS / "parts" / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
        have = {int(f.stem.split("_")[1]) for f in (SHEETS / "parts").glob("part_*.parquet")}
        missing = sorted(set(range(N_PARTS)) - have)
        print(f"parts on the volume {len(have)}, missing {missing}", flush=True)
        workers = max(8, (os.cpu_count() or 16) - 8)
        for a, b in _ranges(missing):
            subprocess.run([sys.executable, "scripts/build_sheets.py", "--workers", str(workers),
                            "--parts", f"{a}-{b}", "--out", str(SHEETS)], check=True)  # fmt: skip
        subprocess.run([sys.executable, "scripts/build_sheets.py", "--finalize", "--out", str(SHEETS)],
                       check=True)  # fmt: skip
        done.touch()
    finally:
        lock.unlink(missing_ok=True)


def _ranges(xs: list[int]):
    out, start, prev = [], None, None
    for x in xs:
        if start is None:
            start = prev = x
        elif x == prev + 1:
            prev = x
        else:
            out.append((start, prev))
            start = prev = x
    if start is not None:
        out.append((start, prev))
    return out


def main() -> None:
    complete_table()
    args = sys.argv[1:]
    print("training:", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "scripts/train_sheetnet.py", *args])
    if r.returncode == 0 and Path("build/query_rows_paired.parquet").exists():
        # paired gate vs Dcut next to the sheet table (no table download); log lands in the model dir
        out = args[args.index("--out") + 1]
        sheets = args[args.index("--sheets") + 1] if "--sheets" in args else "artifacts/sheets"
        log = Path(out).parent / "paired_gate.log"
        with open(log, "w") as f:
            subprocess.run([sys.executable, "scripts/eval_sheetnet_paired.py", "--model", out,
                            "--sheets", sheets, "--device", "cuda", "--query-rows",
                            "build/query_rows_paired.parquet",
                            "--out", str(Path(out).parent / "paired_gate.parquet")],
                           stdout=f, stderr=subprocess.STDOUT)  # fmt: skip
        print(log.read_text()[-1500:], flush=True)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

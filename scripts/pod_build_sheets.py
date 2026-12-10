"""On a RunPod CPU pod with the network volume: build a complete sheet table in one go (all
parts with every core, finalize, memory-mappable arrays) into --sheets-out on the volume, and
write a small summary into --out (the only thing the launcher downloads).

    python scripts/pod_build_sheets.py --out artifacts/sheets_v2_log --sheets-out artifacts/sheets_v2 --with-h
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheets-out", required=True)
    ap.add_argument("--with-h", action="store_true")
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--prob", default="barrier")
    a = ap.parse_args()
    t0 = time.time()
    workers = str(max(8, (os.cpu_count() or 16) - 2))
    extra = ["--with-h"] if a.with_h else []
    if a.v3:  # molecule-aware sheets: build_sheets3 writes the flat arrays and .done itself
        run([sys.executable, "scripts/build_sheets3.py", "--workers", workers, "--out", a.sheets_out,
             "--prob", a.prob])
        run([sys.executable, "scripts/build_sheets3.py", "--finalize", "--out", a.sheets_out])
    else:
        run([sys.executable, "scripts/build_sheets.py", "--workers", workers, "--out", a.sheets_out, *extra])
        run([sys.executable, "scripts/build_sheets.py", "--finalize", "--out", a.sheets_out, *extra])
        run([sys.executable, "scripts/sheets_to_npy.py", "--dir", a.sheets_out])
    Path(a.sheets_out, ".done").touch()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "summary.txt").write_text(f"sheets {a.sheets_out} built in {time.time() - t0:.0f} s\n")
    print(f"done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()

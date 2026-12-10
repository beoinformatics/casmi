"""Delete named paths on the RunPod network volume (run through scripts/runpod_train.py on a small
pod). Only paths under artifacts/ are accepted; sizes before and the free space after are logged.

    python scripts/pod_rm.py --out artifacts/pod_rm_log artifacts/sheets_pod artifacts/fragevents_full
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    lines = []
    for p in a.paths:
        path = Path(p)
        if not str(path).startswith("artifacts/") or ".." in path.parts:
            lines.append(f"refused {p} (not under artifacts/)")
            continue
        if not path.exists():
            lines.append(f"missing {p}")
            continue
        size = subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split()[0]
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        lines.append(f"deleted {p} ({size})")
    df = subprocess.run(["df", "-h", "/workspace"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    lines.append("volume after: " + df)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "rm.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

"""Copy the depth-2 molstore from a running community pod onto the casmi-data network volume
(user, 2026-11-24: keep the 4-hour store on the shared disk). Runs ON a pod that mounts the
volume at /workspace (scripts/runpod_train.py --volume-id ...), pulling with parallel rsync
streams from the source pod; a throwaway key (uploaded next to this script) gives access to the
source pod and is deleted afterwards.

    python scripts/volume_pull_molstore.py --out artifacts/volume_pull --src root@IP --port P \
        --key build/tmp_molstore_key --dest /workspace/molstore_d2_512
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--dest", default="/workspace/molstore_d2_512")
    ap.add_argument("--streams", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    # the network volume ignores chmod (keys there stay 0666 and ssh refuses them):
    # copy the key to pod-local /tmp, and delete the volume copy at once
    vol_key = Path(a.key).resolve()
    key = Path("/tmp/molstore_copy_key")
    shutil.copy(vol_key, key)
    os.chmod(key, 0o600)
    vol_key.unlink(missing_ok=True)
    # (shutil.disk_usage reports the whole storage cluster, not the volume quota)
    used = subprocess.run("du -sb /workspace", shell=True, capture_output=True, text=True)
    print(f"volume in use: {int(used.stdout.split()[0]) / 1e9:.1f} GB of 50", flush=True)
    ssh = f"ssh -i {key} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p {a.port}"
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        f"rsync -a -e '{ssh}' {a.src}:/tmp/molstore/info.json {dest}/", shell=True, check=True
    )

    def pull(k: int) -> int:
        c = f"chunk_{k:04d}"
        for _ in range(3):
            r = subprocess.run(
                f"rsync -a --partial -e '{ssh}' {a.src}:/tmp/molstore/{c} {dest}/", shell=True
            )
            if r.returncode == 0:
                return 0
        return 1

    with ThreadPoolExecutor(a.streams) as ex:
        fails = sum(ex.map(pull, range(143)))
    n = len([p for p in dest.iterdir() if p.name.startswith("chunk_")])
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    key.unlink(missing_ok=True)
    msg = f"copied {n} chunks, {size / 1e9:.1f} GB, failures {fails}, {time.time() - t0:.0f} s -> {dest}"
    print(msg, flush=True)
    (Path(a.out) / "report.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()

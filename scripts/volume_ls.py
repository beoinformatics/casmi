"""List the shared RunPod volume's usage from a tiny CPU pod (read-only, writes nothing).

python scripts/volume_ls.py ["<shell command>"] > build/volume_ls.txt
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import runpod
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from runpod_train import Pod  # noqa: E402

CMD = (
    "du -sh /workspace/* /workspace/.[!.]* 2>/dev/null | sort -h; echo ---; "
    "du -sh /workspace/*/* /workspace/casmi/artifacts/*/* 2>/dev/null | sort -h | tail -70; "
    "echo ---; "
    "du -sh --apparent-size /workspace 2>/dev/null"
)


def main() -> None:
    load_dotenv(".env")
    runpod.api_key = os.environ["RUNPOD_API_KEY"]
    pod = Pod(Path("artifacts/runpod_key"), 0.3)
    try:
        pod.create(
            [],
            "SECURE",
            "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
            10,
            "34lavf6v6q",
            "EU-RO-1",
            cpu="cpu3c-2-4,cpu5c-2-4,cpu3c-4-8,cpu5c-4-8",
        )
        pod.wait_ssh()
        print(pod.ssh(sys.argv[1] if len(sys.argv) > 1 else CMD, check=False).stdout, flush=True)
    finally:
        pod.terminate()


if __name__ == "__main__":
    main()

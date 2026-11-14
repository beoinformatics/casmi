"""Assemble the Kaggle dataset (artifacts + code) and the inference notebook.

    python scripts/package_kaggle.py            # -> build/kaggle_dataset/, build/kaggle_kernel/

Nothing is uploaded. Upload manually (private dataset, then push the notebook):
    kaggle datasets create -p build/kaggle_dataset --dir-mode zip      # first time
    kaggle datasets version -p build/kaggle_dataset --dir-mode zip -m "msg"   # updates
    kaggle kernels push -p build/kaggle_kernel
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
RDKIT_WHEEL_DS = "metric/rdkit-2026-3-3-wheel"

NOTEBOOK_CODE = r"""
import glob, os, subprocess, sys, time
t0 = time.time()

def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"not found: {pattern}"
    return hits[0]

# 1. RDKit 2026.03.3 from the public wheel dataset (offline)
try:
    import rdkit
except ImportError:
    whl_dir = os.path.dirname(find("/kaggle/input/**/rdkit-2026.3.3-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                    f"--find-links={whl_dir}", "rdkit==2026.3.3"], check=True)
import rdkit
print("rdkit", rdkit.__version__)
assert rdkit.__version__ == "2026.03.3"

# 2. our code + artifacts from the private dataset
root = os.path.dirname(find("/kaggle/input/**/casmi_dataset.json"))
sys.path.insert(0, os.path.join(root, "code"))
from casmi import pipeline

# 3. run
test = find("/kaggle/input/**/test.parquet")
sub = pipeline.run(test, root, "/kaggle/working/submission.csv")
print(sub.head())
print(f"total {time.time() - t0:.0f}s")
"""


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="bindewald")
    ap.add_argument("--dataset", default="casmi26-artifacts")
    ap.add_argument("--kernel", default="casmi26-inference")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="build")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    art, out = Path(args.artifacts), Path(args.out)

    ds = out / "kaggle_dataset"
    if ds.exists():
        shutil.rmtree(ds)
    for f in [
        "library/peaks.npz",
        "library/meta.parquet",
        "library/structures.parquet",
        "library/config.json",
        "db/candidates.parquet",
    ]:
        link_or_copy(art / f, ds / f)
    for f in (root / "casmi").rglob("*.py"):
        link_or_copy(f, ds / "code" / f.relative_to(root))
    (ds / "casmi_dataset.json").write_text(json.dumps({"marker": "casmi26 artifacts"}))
    (ds / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "casmi26-artifacts",
                "id": f"{args.user}/{args.dataset}",
                "licenses": [{"name": "other"}],
                "isPrivate": True,
            },
            indent=2,
        )
    )

    kn = out / "kaggle_kernel"
    kn.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": NOTEBOOK_CODE.strip().splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (kn / "inference.ipynb").write_text(json.dumps(nb, indent=1))
    (kn / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{args.user}/{args.kernel}",
                "title": args.kernel,
                "code_file": "inference.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": False,
                "enable_internet": False,
                "dataset_sources": [f"{args.user}/{args.dataset}", RDKIT_WHEEL_DS],
                "competition_sources": [COMP],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
    )
    # keep a copy of the notebook in the repo (AGENTS.md layout)
    link_or_copy(kn / "inference.ipynb", root / "kaggle" / "inference.ipynb")
    size = sum(f.stat().st_size for f in ds.rglob("*") if f.is_file())
    print(f"dataset: {ds} ({size / 1e9:.2f} GB)\nkernel:  {kn}")


if __name__ == "__main__":
    main()

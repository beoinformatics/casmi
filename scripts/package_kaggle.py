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
import subprocess
import time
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

# 2. artifacts (library), code (newest code dataset wins), optional full candidate DB
root = os.path.dirname(find("/kaggle/input/**/casmi_dataset.json"))
code = glob.glob("/kaggle/input/**/casmi_code.json", recursive=True)
code_dir = os.path.join(os.path.dirname(code[0]), "code") if code else os.path.join(root, "code")
sys.path.insert(0, code_dir)
dbf = glob.glob("/kaggle/input/**/casmi_db_full.json", recursive=True)
fpf = glob.glob("/kaggle/input/**/casmi_fp_full.json", recursive=True)
models = glob.glob("/kaggle/input/**/casmi_models.json", recursive=True)
libx = glob.glob("/kaggle/input/**/casmi_libext.json", recursive=True)
tier = glob.glob("/kaggle/input/**/casmi_tier.json", recursive=True)
if models or dbf or libx or tier:  # separate datasets (models; full DB; libraries): one merged tree
    merged = "/kaggle/working/artifacts"
    os.makedirs(merged, exist_ok=True)
    for name in os.listdir(root):
        if name != "models" and not os.path.exists(os.path.join(merged, name)):
            os.symlink(os.path.join(root, name), os.path.join(merged, name))
    if models:
        mdir = os.path.join(os.path.dirname(models[0]), "models")
        if not os.path.exists(os.path.join(merged, "models")):
            os.symlink(mdir, os.path.join(merged, "models"))
    for x in libx:  # external libraries (library_ext_<name>/) and analog indexes (analog*/)
        for name in os.listdir(os.path.dirname(x)):
            if name.startswith(("library_ext", "analog")) and not os.path.exists(
                os.path.join(merged, name)
            ):
                os.symlink(os.path.join(os.path.dirname(x), name), os.path.join(merged, name))
    # two-tier: curated main DB (db_cur/) + the full DB's newer cid_meta; a dataset without a
    # db_full/ folder (e.g. casmi26-db-np) supplies db_cur before casmi26-tier's own copy
    tier.sort(key=lambda t: os.path.isdir(os.path.join(os.path.dirname(t), "db_full")))
    for t in tier:
        src = os.path.join(os.path.dirname(t), "db_cur")
        if os.path.isdir(src) and not os.path.exists(os.path.join(merged, "db_cur")):
            os.symlink(src, os.path.join(merged, "db_cur"))
    if dbf:
        dfull = os.path.join(merged, "db_full")
        os.makedirs(dfull, exist_ok=True)
        ddirs = [os.path.join(os.path.dirname(t), "db_full") for t in tier]
        ddirs.append(os.path.join(os.path.dirname(dbf[0]), "db"))
        for ddir in ddirs:  # the tier dataset's cid_meta wins over the db-full copy
            for f in os.listdir(ddir) if os.path.isdir(ddir) else []:
                if not os.path.exists(os.path.join(dfull, f)):
                    os.symlink(os.path.join(ddir, f), os.path.join(dfull, f))
        if fpf and not os.path.exists(os.path.join(dfull, "fp_morgan2_2048_zst")):
            os.symlink(os.path.dirname(fpf[0]), os.path.join(dfull, "fp_morgan2_2048_zst"))
    # extra artifact folders shipped as their own datasets (e.g. casmi26-sheets -> sheets/)
    for d in glob.glob("/kaggle/input/*"):
        for name in ("sheets",):
            if os.path.isdir(os.path.join(d, name)) and not os.path.exists(os.path.join(merged, name)):
                os.symlink(os.path.join(d, name), os.path.join(merged, name))
    root = merged
import json
from casmi import pipeline
CFG = json.loads('__CFG__')   # {"ranker": "learned", "model": "models/gpu1", "prior_weight": 0.2}
# cfg "db" selects artifacts/<db> (db or db_full); the legacy --db path is only for the baseline
db_path = os.path.join(root, "db_full", "candidates.parquet") if dbf and "db" not in CFG else None
print("code:", code_dir, "| db:", CFG.get("db", db_path or "db"), "| models:", bool(models))

# 3. run
test = find("/kaggle/input/**/test.parquet")
sub = pipeline.run(test, root, "/kaggle/working/submission.csv", cfg=CFG, db_path=db_path)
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
    ap.add_argument(
        "--db-full",
        default="",
        help="directory with the full candidate DB (candidates.parquet, fp_morgan2_2048_zst/,"
        " cid_meta.parquet) -> dataset casmi26-db-full, mounted as artifacts/db_full",
    )
    ap.add_argument("--cfg", default="{}", help="pipeline cfg dict (JSON) baked into the notebook")
    ap.add_argument(
        "--library-extra",
        nargs="*",
        default=[],
        help="artifacts/<dir> external library indexes (scripts/build_external_library.py) ->"
        " small dataset casmi26-libext; pair with cfg library_extra",
    )
    ap.add_argument(
        "--sources",
        nargs="*",
        default=[],
        help="already-uploaded datasets to attach as they are (e.g. casmi26-tier casmi26-db-full"
        " casmi26-fp-full for the two-tier config)",
    )
    ap.add_argument("--skip-artifacts", action="store_true", help="don't rebuild kaggle_dataset")
    ap.add_argument("--models", nargs="*", default=["gpu1"], help="artifacts/models/<name> to ship")
    ap.add_argument(
        "--fusion",
        nargs="*",
        default=["fusion"],
        help="artifacts/models/<name>/{model.txt,fusion.json} LightGBM fusion models to ship",
    )
    ap.add_argument(
        "--analog",
        nargs="*",
        default=[],
        help="artifacts/<dir> analog indexes (frag.npz, nl.npz, rows.parquet, layout.json, "
        "config.json), shipped in the casmi26-libext dataset next to the external libraries",
    )
    ap.add_argument(
        "--push-code",
        action="store_true",
        help="also version the casmi26-code dataset (needed whenever casmi/ changed; v8 of the"
        " notebook ran stale code because this step was manual)",
    )
    ap.add_argument(
        "--models-dataset",
        action="store_true",
        help="ship models in the separate small dataset casmi26-models (fast to version)",
    )
    ap.add_argument("--gpu", action="store_true", help="notebook on a GPU (ICEBERG probe)")
    ap.add_argument(
        "--extra-sources", nargs="*", default=[], help="more Kaggle datasets to attach (owner/slug)"
    )
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    art, out = Path(args.artifacts), Path(args.out)

    ds = out / "kaggle_dataset"
    if ds.exists() and not args.skip_artifacts:
        shutil.rmtree(ds)
    art_files = [
        "library/peaks.npz",
        "library/meta.parquet",
        "library/structures.parquet",
        "library/config.json",
        "db/candidates.parquet",
        "db/fp_morgan2_2048.npy",
        *[f"models/{m}/{f}" for m in args.models for f in ("model.pt", "config.json")],
        *[f for f in ("db/cid_meta.parquet",) if (art / f).exists()],
        *[
            f"models/{m}/{f}"
            for m in args.fusion
            for f in ("model.txt", "fusion.json")
            if (art / "models" / m / f).exists()
        ],
    ]
    for f in [] if args.skip_artifacts else art_files:
        link_or_copy(art / f, ds / f)
    if not args.skip_artifacts:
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

    # small code-only dataset (fast to version)
    cd = out / "kaggle_code"
    if cd.exists():
        shutil.rmtree(cd)
    for f in (root / "casmi").rglob("*.py"):
        link_or_copy(f, cd / "code" / f.relative_to(root))
    (cd / "casmi_code.json").write_text(json.dumps({"marker": "casmi26 code"}))
    (cd / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "casmi26-code",
                "id": f"{args.user}/casmi26-code",
                "licenses": [{"name": "other"}],
                "isPrivate": True,
            },
            indent=2,
        )
    )
    if args.push_code:
        # per-version stamp: `datasets status` says "ready" for the previous version while the
        # new one processes (009 v15 ran stale inputs); wait until the file list shows the stamp
        stamp = f"stamp-{int(time.time())}.txt"
        (cd / "code" / stamp).write_text(stamp)
        subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(cd), "--dir-mode", "zip", "-m", "code"],
            check=True,
        )
        for _ in range(90):
            r = subprocess.run(
                ["kaggle", "datasets", "files", f"{args.user}/casmi26-code", "--page-size", "500"],
                capture_output=True,
                text=True,
            )
            if stamp in r.stdout:
                break
            time.sleep(20)
        else:
            raise SystemExit("casmi26-code: new version not visible after 30 min")
        print(f"code dataset: version with {stamp} is live", flush=True)
    # models dataset (optional, small): models/<name>/{model.pt, config.json} (+ fusion)
    sources = [f"{args.user}/{args.dataset}", f"{args.user}/casmi26-code", RDKIT_WHEEL_DS]
    if args.models_dataset:
        md = out / "kaggle_models"
        if md.exists():
            shutil.rmtree(md)
        for m in args.models:
            # weights + config, and small tables (e.g. models/physics_v1: bond barriers)
            d = art / "models" / m
            names = {"model.pt", "config.json"} | {
                f.name
                for f in d.iterdir()
                if f.suffix in (".parquet", ".json", ".npy") and f.is_file()
            }
            for f in sorted(names):
                if (d / f).exists():
                    link_or_copy(d / f, md / "models" / m / f)
        for m in args.fusion:
            for f in ("model.txt", "fusion.json"):
                if (art / "models" / m / f).exists():
                    link_or_copy(art / "models" / m / f, md / "models" / m / f)
        (md / "casmi_models.json").write_text(json.dumps({"marker": "casmi26 models"}))
        (md / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "casmi26-models",
                    "id": f"{args.user}/casmi26-models",
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                },
                indent=2,
            )
        )
        sources.append(f"{args.user}/casmi26-models")
    if args.library_extra or args.analog:
        ld = out / "kaggle_libext"
        if ld.exists():
            shutil.rmtree(ld)
        for d in args.library_extra:
            for f in ("peaks.npz", "meta.parquet", "structures.parquet", "config.json"):
                link_or_copy(art / d / f, ld / d / f)
        for d in args.analog:
            for f in ("frag.npz", "nl.npz", "rows.parquet", "layout.json", "config.json"):
                if (art / d / f).exists():
                    link_or_copy(art / d / f, ld / d / f)
        (ld / "casmi_libext.json").write_text(json.dumps({"marker": "casmi26 external libraries"}))
        (ld / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "casmi26-libext",
                    "id": f"{args.user}/casmi26-libext",
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                },
                indent=2,
            )
        )
        sources.append(f"{args.user}/casmi26-libext")
    if args.db_full:
        dd = out / "kaggle_db_full"
        if dd.exists():
            shutil.rmtree(dd)
        src = Path(args.db_full)
        for f in ("candidates.parquet", "cid_meta.parquet"):
            if (src / f).exists():
                link_or_copy(src / f, dd / "db" / f)
        (dd / "casmi_db_full.json").write_text(json.dumps({"marker": "casmi26 db full"}))
        # the chunked fingerprint store (fpstore.ChunkedFP) is its own flat dataset, so a DB
        # update doesn't re-upload 4.4 GB of fingerprints and vice versa (upload with
        # --dir-mode skip; the notebook links the dataset dir as db_full/fp_morgan2_2048_zst)
        fd = out / "kaggle_fp_full"
        if fd.exists():
            shutil.rmtree(fd)
        for f in (src / "fp_morgan2_2048_zst").glob("*"):
            link_or_copy(f, fd / f.name)
        (fd / "casmi_fp_full.json").write_text(json.dumps({"marker": "casmi26 fp full"}))
        (fd / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "casmi26-fp-full",
                    "id": f"{args.user}/casmi26-fp-full",
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                },
                indent=2,
            )
        )
        sources.append(f"{args.user}/casmi26-fp-full")
        (dd / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "casmi26-db-full",
                    "id": f"{args.user}/casmi26-db-full",
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                },
                indent=2,
            )
        )
        sources.append(f"{args.user}/casmi26-db-full")

    for x in args.sources:
        ref = x if "/" in x else f"{args.user}/{x}"
        if ref not in sources:
            sources.append(ref)
    kn = out / "kaggle_kernel"
    kn.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": NOTEBOOK_CODE.replace("__CFG__", args.cfg)
                .strip()
                .splitlines(keepends=True),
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
                "enable_gpu": bool(args.gpu),
                "enable_internet": False,
                "dataset_sources": sources + list(args.extra_sources),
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

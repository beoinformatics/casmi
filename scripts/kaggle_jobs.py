"""Run repo jobs (evaluations, feature builds, diagnostics) on free Kaggle CPU notebooks.

    python scripts/kaggle_jobs.py --jobs-file jobs.json --analog artifacts/pod_an1/analog_ext \
        --models cleavage_v4 fusion_an_doc --push --wait

Builds a small private dataset ``casmi26-eval`` (validation splits, row caches, scripts/, optional
analog indexes and extra model dirs) and a script kernel ``casmi26-jobs`` that attaches it next to
casmi26-artifacts / casmi26-code / casmi26-models / casmi26-libext and the RDKit wheel, assembles
one ``artifacts/`` tree from them, and runs the JSON job list with scripts/pod_jobs.py. Everything
written under ``/kaggle/working/out`` comes back with ``kaggle kernels output``.

Jobs are argv lists exactly as for pod_jobs.py, with paths relative to the repo root (e.g.
``artifacts/models/gpu3``); write results under ``out/`` (mapped to /kaggle/working/out).
Kaggle CPU sessions: 4 cores, 30 GB RAM, 12 h, no GPU, no internet. The competition data itself is
not attached: evaluate.py runs from ``rows_cache.parquet`` when train.parquet is absent.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RDKIT_WHEEL_DS = "metric/rdkit-2026-3-3-wheel"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
EVAL_FILES = [
    "splits/row_assign.parquet",
    "splits/structures.parquet",
    "splits/info.json",
    "splits/val_doc.parquet",
    "rows_cache.parquet",
    "train_ik14.parquet",
    "ce_inst_cache.parquet",
]

NOTEBOOK_CODE = r"""
import glob, json, os, subprocess, sys, time
t0 = time.time()

def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"not found: {pattern}"
    return hits[0]

try:
    import rdkit
except ImportError:
    whl_dir = os.path.dirname(find("/kaggle/input/**/rdkit-2026.3.3-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                    f"--find-links={whl_dir}", "rdkit==2026.3.3"], check=True)
import rdkit
assert rdkit.__version__ == "2026.03.3", rdkit.__version__

# one artifacts/ tree: every dataset's top-level entries, models/ merged from all of them
run = "/kaggle/working/run"
art = os.path.join(run, "artifacts")
os.makedirs(os.path.join(art, "models"), exist_ok=True)
markers = ["casmi_dataset.json", "casmi_libext.json", "casmi_eval.json", "casmi_models.json"]
roots = [os.path.dirname(f) for m in markers
         for f in glob.glob(f"/kaggle/input/**/{m}", recursive=True)]
for root in roots:
    for name in os.listdir(root):
        src = os.path.join(root, name)
        if name in ("code", "scripts") or name.endswith(".json"):
            continue
        if name == "models":
            for mname in os.listdir(src):
                dst = os.path.join(art, "models", mname)
                if not os.path.exists(dst):
                    os.symlink(os.path.join(src, mname), dst)
            continue
        dst = os.path.join(art, name)
        if not os.path.exists(dst):
            os.symlink(src, dst)
code = sorted(glob.glob("/kaggle/input/**/casmi_code.json", recursive=True))
code_dir = os.path.join(os.path.dirname(code[-1]), "code")
if not os.path.exists(os.path.join(run, "casmi")):
    os.symlink(os.path.join(code_dir, "casmi"), os.path.join(run, "casmi"))
ev = os.path.dirname(find("/kaggle/input/**/casmi_eval.json"))
if not os.path.exists(os.path.join(run, "scripts")):
    os.symlink(os.path.join(ev, "scripts"), os.path.join(run, "scripts"))
if not os.path.exists(os.path.join(run, "out")):
    os.symlink("/kaggle/working/out", os.path.join(run, "out"))
os.makedirs("/kaggle/working/out", exist_ok=True)
# --competition: the competition files (train.parquet ...) as data/raw, read in place
comp = glob.glob("/kaggle/input/**/train.parquet", recursive=True)
if comp and not os.path.exists(os.path.join(run, "data", "raw")):
    os.makedirs(os.path.join(run, "data"), exist_ok=True)
    os.symlink(os.path.dirname(comp[0]), os.path.join(run, "data", "raw"))
    print("data/raw ->", os.path.dirname(comp[0]))
# two-tier inputs: casmi26-tier (db_cur/, db_full/cid_meta.parquet) + casmi26-db-full (db/) +
# casmi26-fp-full (chunked fingerprints) -> one real artifacts/db_full directory
tier = glob.glob("/kaggle/input/**/casmi_tier.json", recursive=True)
dbf = glob.glob("/kaggle/input/**/casmi_db_full.json", recursive=True)
fpf = glob.glob("/kaggle/input/**/casmi_fp_full.json", recursive=True)
for t in tier:
    src = os.path.join(os.path.dirname(t), "db_cur")
    if os.path.isdir(src) and not os.path.exists(os.path.join(art, "db_cur")):
        os.symlink(src, os.path.join(art, "db_cur"))
if dbf:
    dfull = os.path.join(art, "db_full")
    os.makedirs(dfull, exist_ok=True)
    dirs = [os.path.join(os.path.dirname(t), "db_full") for t in tier]
    dirs.append(os.path.join(os.path.dirname(dbf[0]), "db"))
    for ddir in dirs:  # the tier dataset's newer cid_meta wins over the db-full copy
        for f in os.listdir(ddir) if os.path.isdir(ddir) else []:
            if not os.path.exists(os.path.join(dfull, f)):
                os.symlink(os.path.join(ddir, f), os.path.join(dfull, f))
    if fpf and not os.path.exists(os.path.join(dfull, "fp_morgan2_2048_zst")):
        os.symlink(os.path.dirname(fpf[0]), os.path.join(dfull, "fp_morgan2_2048_zst"))
    print("db_full:", sorted(os.listdir(dfull)))
print("artifacts:", sorted(os.listdir(art)))
print("models:", sorted(os.listdir(os.path.join(art, "models"))))
print(f"setup {time.time() - t0:.0f}s", flush=True)

__PIP__
import base64
JOBS = json.loads(base64.b64decode("__JOBS__").decode())
env = {**os.environ, "PYTHONPATH": run, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
PAR = __PARALLEL__
env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, 4 // PAR))
r = subprocess.run([sys.executable, "scripts/pod_jobs.py", "--out", "out",
                    "--threads", str(max(1, 4 // PAR)), "--parallel", str(PAR),
                    "--tail", "60", "--jobs", json.dumps(JOBS)], cwd=run, env=env)
print(f"total {time.time() - t0:.0f}s, exit {r.returncode}")
"""


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="bindewald")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="build")
    ap.add_argument("--jobs-file", required=True, help="JSON list of argv lists")
    ap.add_argument("--analog", nargs="*", default=[], help="analog index dirs under artifacts/")
    ap.add_argument(
        "--models", nargs="*", default=[], help="artifacts/models/<name> dirs to add (any files)"
    )
    ap.add_argument(
        "--dirs",
        nargs="*",
        default=[],
        help="other artifacts/<dir> directories to add (files only), e.g. parity",
    )
    ap.add_argument("--kernel", default="casmi26-jobs")
    ap.add_argument(
        "--title",
        default="",
        help="kernel title; Kaggle derives the kernel slug from the title, so it defaults to"
        " --kernel (a different title breaks status polling: 'casmi26 family eval' became"
        " casmi26-family-eval while --kernel said casmi26-fam-eval)",
    )
    ap.add_argument(
        "--sources",
        nargs="*",
        default=[],
        help="extra datasets to attach, e.g. casmi26-tier casmi26-db-full casmi26-fp-full",
    )
    ap.add_argument("--parallel", type=int, default=1, help="jobs at once (shards), 4 cores shared")
    ap.add_argument(
        "--competition",
        action="store_true",
        help="attach the competition data (train.parquet as data/raw) for builds that need peaks",
    )
    ap.add_argument("--skip-dataset", action="store_true", help="don't rebuild/upload casmi26-eval")
    ap.add_argument("--internet", action="store_true", help="kernel with internet (pip installs)")
    ap.add_argument("--pip", nargs="*", default=[], help="packages to pip install at kernel start")
    ap.add_argument("--push", action="store_true", help="upload the dataset version + kernel")
    ap.add_argument("--wait", action="store_true", help="poll the kernel and download its output")
    args = ap.parse_args()
    args.title = args.title or args.kernel
    root = Path(__file__).resolve().parents[1]
    art = root / args.artifacts
    out = Path(args.out)
    jobs = json.loads(Path(args.jobs_file).read_text())

    if not args.skip_dataset:
        ds = out / "kaggle_eval"
        if ds.exists():
            shutil.rmtree(ds)
        for f in EVAL_FILES:
            if (art / f).exists():
                link_or_copy(art / f, ds / f)
        for f in (root / "scripts").glob("*.py"):
            link_or_copy(f, ds / "scripts" / f.name)
        for d in args.analog + args.dirs:  # whole trees (binaries such as artifacts/xtb included)
            for f in (art / d).rglob("*"):
                if f.is_file():
                    link_or_copy(f, ds / Path(d).name / f.relative_to(art / d))
        for m in args.models:
            for f in (art / "models" / m).iterdir():
                if f.is_file():
                    link_or_copy(f, ds / "models" / m / f.name)
        # a per-version stamp file: `kaggle datasets status` says "ready" for the *previous*
        # version while the new one is processing, and a kernel pushed then attaches the old
        # version (009 v15, parity v1); the push below waits until the file list shows the stamp
        stamp = f"stamp-{int(time.time())}.txt"
        (ds / stamp).write_text(stamp)
        (ds / "casmi_eval.json").write_text(json.dumps({"marker": "casmi26 eval inputs"}))
        (ds / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "casmi26-eval",
                    "id": f"{args.user}/casmi26-eval",
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                },
                indent=2,
            )
        )
        size = sum(f.stat().st_size for f in ds.rglob("*") if f.is_file()) / 1e6
        print(f"eval dataset: {size:.0f} MB -> {ds}")

    kd = out / "kaggle_jobs"
    kd.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode(json.dumps(jobs).encode()).decode()
    pip_line = (
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', "
        + ", ".join(repr(p) for p in args.pip)
        + "], check=True)\n"
        if args.pip
        else ""
    )
    (kd / "jobs.py").write_text(
        NOTEBOOK_CODE.replace("__JOBS__", b64)
        .replace("__PARALLEL__", str(args.parallel))
        .replace("__PIP__\n", pip_line)
    )
    (kd / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{args.user}/{args.kernel}",
                "title": args.title,
                "code_file": "jobs.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_tpu": False,
                "enable_internet": bool(args.internet),
                "dataset_sources": [
                    f"{args.user}/casmi26-artifacts",
                    f"{args.user}/casmi26-code",
                    f"{args.user}/casmi26-models",
                    f"{args.user}/casmi26-libext",
                    f"{args.user}/casmi26-eval",
                    RDKIT_WHEEL_DS,
                    *[x if "/" in x else f"{args.user}/{x}" for x in args.sources],
                ],
                "competition_sources": [COMPETITION] if args.competition else [],
                "kernel_sources": [],
            },
            indent=2,
        )
    )
    print(f"kernel -> {kd} ({len(jobs)} jobs)")
    if not args.push:
        return
    if not args.skip_dataset:
        ds = out / "kaggle_eval"
        r = run(["kaggle", "datasets", "status", f"{args.user}/casmi26-eval"], check=False)
        if "ready" in (r.stdout + r.stderr).lower():
            r = run(
                ["kaggle", "datasets", "version", "-p", str(ds), "--dir-mode", "zip", "-m", "jobs"]
            )
        else:
            r = run(["kaggle", "datasets", "create", "-p", str(ds), "--dir-mode", "zip"])
        print(r.stdout.strip()[-200:])
        for _ in range(90):  # wait until the new version is the one kernels will attach
            s = run(
                ["kaggle", "datasets", "files", f"{args.user}/casmi26-eval", "--page-size", "500"],
                check=False,
            )
            if stamp in s.stdout:
                print(f"dataset version with {stamp} is live", flush=True)
                break
            time.sleep(20)
        else:
            sys.exit("casmi26-eval: new version not visible after 30 min")
    r = run(["kaggle", "kernels", "push", "-p", str(kd)])
    print(r.stdout.strip()[-200:])
    if not args.wait:
        return
    ref = f"{args.user}/{args.kernel}"
    t0 = time.time()
    while True:
        time.sleep(60)
        s = run(["kaggle", "kernels", "status", ref], check=False)
        txt = (s.stdout + s.stderr).strip()
        print(f"[{time.strftime('%H:%M')}] {txt[-80:]}", flush=True)
        low = txt.lower()
        if "complete" in low or "error" in low or "cancel" in low:
            break
        if time.time() - t0 > 13 * 3600:
            print("gave up waiting")
            sys.exit(1)
    dest = out / "kaggle_jobs_out"
    dest.mkdir(parents=True, exist_ok=True)
    r = run(["kaggle", "kernels", "output", ref, "-p", str(dest)], check=False)
    print(r.stdout.strip()[-300:])
    print(f"output -> {dest}")


if __name__ == "__main__":
    main()

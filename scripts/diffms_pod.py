"""DiffMS pilot on a pod (decision 2026-11-24): DiffMS out of the box generates structures for
our pilot queries (scripts/diffms_pilot_data.py); its own test pipeline does the sampling.

Steps (all pod-local under /tmp/diffms, except the outputs):
1. pip install DiffMS's runtime dependencies (not its old pins: torch comes with the image).
2. Copy the DiffMS source, unpack the checkpoints (decoder, diffms_msg, diffms_canopus).
3. Download DiffMS's MassSpecGym data (Zenodo 23542112, msg_preprocessed). Its train / val
   splits stay for the statistics the diffusion noise model is built from (atom and bond
   marginals); the test split becomes our pilot queries only.
4. Run src/spec2mol_main.py with general.test_only=<checkpoint>, wandb off.
5. Collect the generated molecules (preds/*.pkl, in DiffMS's shuffled test order) and map them
   back to our pilot specs through the true molecules' InChIKeys -> <out>/samples.tsv
   (spec, sample index, SMILES) plus the raw pickles.

    python scripts/diffms_pod.py --out artifacts/diffms_pilot_out --ckpt diffms_msg.ckpt
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

WORK = Path("/tmp/diffms")
# encoder sizes of the MSG model (configs/model/model_default.yaml: "Large Model Default (MSG)")
MSG_SIZES = "model.encoder_hidden_dim=512 model.encoder_magma_modulo=2048"
MSG_URL = "https://zenodo.org/records/23542112/files/msg_preprocessed.tar.gz?download=1"
DEPS = [
    "torch_geometric",
    "pytorch_lightning>=2.0,<2.5",
    "hydra-core==1.3.2",
    "omegaconf==2.3.0",
    "overrides",
    "torchmetrics==0.11.4",
    "wandb",
    "h5py",
    "seaborn",
    "tqdm-joblib",
    "matplotlib",
]


def run(cmd: str, cwd=None) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/diffms_pilot_out")
    ap.add_argument("--ckpt", default="diffms_msg.ckpt")
    ap.add_argument("--pilot", default="data/external/diffms_pilot")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--steps", type=int, default=0, help="diffusion steps (0: default 500)")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    # system libraries RDKit's drawing module needs (DiffMS imports it); absent in the pod image
    run(
        "apt-get install -y -qq libxrender1 libxext6 libsm6 libgl1 > /dev/null 2>&1 || "
        "(apt-get update -qq > /dev/null && apt-get install -y -qq libxrender1 libxext6 libsm6 libgl1 > /dev/null)"
    )
    run(f"{sys.executable} -m pip install -q " + " ".join(f"'{d}'" for d in DEPS))

    WORK.mkdir(parents=True, exist_ok=True)
    src = WORK / "DiffMS"
    if not src.exists():
        shutil.copytree(repo / "data/external/diffms_src/DiffMS", src)
    if not (WORK / "checkpoints").exists():
        run(
            f"tar --no-same-owner -xzf {repo}/data/external/diffms_ckpt/diffms_checkpoints.tar.gz -C {WORK}"
        )
    msg = src / "data" / "msg"
    if not (msg / "labels.tsv").exists():
        (src / "data").mkdir(exist_ok=True)
        run(f"wget -q -O {WORK}/msg.tar.gz '{MSG_URL}'")
        run(f"tar --no-same-owner -xzf {WORK}/msg.tar.gz -C {src / 'data'}")
        cand = [p for p in (src / "data").iterdir() if p.is_dir() and p.name != "msg"]
        if not msg.exists() and cand:
            cand[0].rename(msg)
    print("msg data:", sorted(p.name for p in msg.iterdir()), flush=True)
    print(f"setup done in {time.time() - t0:.0f} s", flush=True)

    # our pilot specs become the only test split
    pilot = repo / a.pilot
    labels = pd.read_csv(msg / "labels.tsv", sep="\t")
    split = pd.read_csv(msg / "split.tsv", sep="\t")
    ours = pd.read_csv(pilot / "labels.tsv", sep="\t")
    keep_cols = [c for c in labels.columns if c in ours.columns]
    labels = pd.concat([labels[~labels.spec.isin(ours.spec)], ours[keep_cols]], ignore_index=True)
    labels.to_csv(msg / "labels.tsv", sep="\t", index=False)
    split = split[split.split != "test"]
    split = pd.concat(
        [split, pd.DataFrame({"name": ours.spec, "split": "test"})], ignore_index=True
    )
    split.to_csv(msg / "split.tsv", sep="\t", index=False)
    sub = msg / "subformulae" / "default_subformulae"
    sub.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(pilot / "subformulae/default_subformulae/*.json")):
        shutil.copy(f, sub)
    # the loader only takes spectra with a .ms file in spec_files/
    for f in glob.glob(str(pilot / "spec_files/*.ms")):
        shutil.copy(f, msg / "spec_files")
    print(f"labels {len(labels):,}, split {split.split.value_counts().to_dict()}", flush=True)

    # import check first: a missing module shows up in seconds, not after the data module
    run(
        f"PYTHONPATH={src}:{src}/src {sys.executable} -c 'import src.spec2mol_main, "
        'src.diffusion_model_spec2mol, src.datasets.spec2mol_dataset; print("imports ok")\'',
        cwd=src,
    )
    ckpt = WORK / "checkpoints" / a.ckpt
    # test only with the published weights (plain state dict): our driver, not spec2mol_main
    run(
        f"PYTHONPATH={src}:{src}/src {sys.executable} {repo}/scripts/diffms_driver.py "
        f"{src} {ckpt} {a.samples} {MSG_SIZES if 'msg' in a.ckpt else ''}"
        f"{f' model.diffusion_steps={a.steps}' if a.steps else ''}",
        cwd=src,
    )

    preds = sorted(glob.glob(str(src / "outputs/casmi/run/preds/*_pred_*.pkl")))
    print(f"{len(preds)} prediction files; {time.time() - t0:.0f} s", flush=True)
    from rdkit import Chem

    key_to_spec = dict(zip(ours.inchikey.str.slice(0, 14), ours.spec, strict=True))
    rows = []
    for pf in preds:
        tf = pf.replace("_pred_", "_true_")
        pred, true = pickle.load(open(pf, "rb")), pickle.load(open(tf, "rb"))
        shutil.copy(pf, out)
        shutil.copy(tf, out)
        for mols, t in zip(pred, true, strict=True):
            spec = key_to_spec.get(Chem.MolToInchiKey(t)[:14]) if t is not None else None
            for i, m in enumerate(mols):
                smi = Chem.MolToSmiles(m) if m is not None else ""
                rows.append({"spec": spec, "sample": i, "smiles": smi})
    pd.DataFrame(rows).to_csv(out / "samples.tsv", sep="\t", index=False)
    print(
        f"{len(rows):,} samples -> {out / 'samples.tsv'}; done in {time.time() - t0:.0f} s",
        flush=True,
    )
    os.system(f"cp -r {src}/outputs {out}/run_outputs 2>/dev/null")


if __name__ == "__main__":
    main()

"""What does the peak-fragment score rely on? Holdout top-1 among the 1 + n_cross candidates
(the training task) for a checkpoint, with parts switched off on the SAME batches:

    none        the model as trained
    phi_zero    no peak-fragment mass matches (fragments by structure only)
    only_whole  only the intact-molecule token (a two-tower shortcut through the back door)
    no_whole    all fragments except the intact molecule

    python scripts/ablate_peakatom.py artifacts/models/peakatom_v2 --batches 8 --batch 32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_contrastive import to_torch  # noqa: E402
from train_peakatom import PeakAtomSampler, SmilesStore, pair_scores  # noqa: E402

from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.models.data import SamplerConfig  # noqa: E402
from casmi.models.merged import MergedConfig  # noqa: E402
from casmi.models.peakatom import PeakAtomConfig, PeakAtomModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--fp", default="artifacts/db/fp_morgan2_2048.npy")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--index", default="artifacts/train/index.npz")
    args = ap.parse_args()
    p = Path(args.model)
    cfg = json.loads((p / "config.json").read_text())
    mcfg, pcfg = MergedConfig(**cfg["merged"]), PeakAtomConfig(**cfg["peakatom"])
    scfg = SamplerConfig(**{**cfg["sampler"], "batch_size": args.batch, "seed": 123})
    torch.manual_seed(0)
    sampler = PeakAtomSampler(
        SpectralLibrary(args.library), np.load(args.fp, mmap_mode="r"), args.index, scfg
    )
    sampler.merge_cfg = mcfg
    sampler.setup(SmilesStore(args.db), pcfg)
    model = PeakAtomModel(mcfg, pcfg)
    model.load_state_dict(torch.load(p / "model.pt", map_location="cpu"))
    model.eval()
    batches = [to_torch(sampler.batch(holdout=True), "cpu") for _ in range(args.batches)]
    res: dict = {}
    with torch.no_grad():
        for ab in ("none", "phi_zero", "only_whole", "no_whole"):
            model.ablate = "" if ab == "none" else ab
            t2, tx = [], []
            for b in batches:
                emb, z, tok, cls = model.encode_spectra(b)
                s2, tot = pair_scores(model, b, emb, z, tok, cls, pcfg.n_cross, False)
                t2.append((s2.argmax(1) == 0).float().mean().item())
                tx.append((tot.argmax(1) == 0).float().mean().item())
            res[ab] = float(np.mean(tx))
            res["twotower"] = float(np.mean(t2))
    n = args.batches * args.batch
    c = 1 + pcfg.n_cross
    print(f"holdout top-1 among {c} candidates, {n} molecules (chance {1 / c:.3f}):")
    for k, v in res.items():
        print(f"  {k:12s} {v:.3f}")


if __name__ == "__main__":
    main()

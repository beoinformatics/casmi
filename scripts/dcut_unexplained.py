"""Trained Dcut: how much of the true candidate's top-3 peaks (those an ion of one of its fragments
matches) the last cross layer assigns to 'unexplained' (EXPERIMENTS 2026-11-24, "Dcut: top-peak
term inactive"). Six fixed holdout batches of 16 examples, CPU.

    python scripts/dcut_unexplained.py [--model artifacts/models/peakatom_Dcut]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_peakatom as tp  # noqa: E402
from train_contrastive import to_torch  # noqa: E402

from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.models.data import SamplerConfig  # noqa: E402
from casmi.models.merged import MergedConfig  # noqa: E402
from casmi.models.peakatom import PeakAtomConfig, PeakAtomModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/models/peakatom_Dcut")
    ap.add_argument("--batches", type=int, default=6)
    a = ap.parse_args()
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    mcfg, pcfg = MergedConfig(**cfg["merged"]), PeakAtomConfig(**cfg["peakatom"])
    sc = SamplerConfig(**{**cfg["sampler"], "batch_size": 16})
    s = tp.PeakAtomSampler(
        SpectralLibrary("artifacts/library"),
        np.load("artifacts/db/fp_morgan2_2048.npy", mmap_mode="r"),
        "artifacts/train/index.npz",
        sc,
    )
    s.merge_cfg = mcfg
    s.setup(
        tp.SmilesStore("artifacts/db/candidates.parquet"),
        pcfg,
        "",
        "artifacts/cleave/bond_barriers",
    )
    m = PeakAtomModel(mcfg, pcfg)
    m.load_state_dict(torch.load(Path(a.model) / "model.pt", map_location="cpu"))
    m.eval()
    s.rng = np.random.default_rng(10_000)
    u_top, cov, u_all = [], [], []
    with torch.no_grad():
        for _ in range(a.batches):
            b = to_torch(s.batch(holdout=True), torch.device("cpu"))
            emb, z, tok, cls = m.encode_spectra(b)
            _, tot = tp.pair_scores(m, b, emb, z, tok, cls, pcfg.n_cross, False)
            _, u, c = tp.top_peak_term(m, b, tot.shape[1], 3)
            u_top.append(u)
            cov.append(c)
            uu = m.cross[-1].last_unexpl.view(tot.shape[0], tot.shape[1], -1)[:, 0]
            u_all.append(float((uu * b["mask"]).sum() / b["mask"].sum()))
    print(
        f"{a.model}, true candidate: top-3 peaks with a fragment-ion match {np.mean(cov):.2f}; "
        f"their share assigned to 'unexplained' {np.mean(u_top):.3f}; "
        f"all peaks {np.mean(u_all):.3f}"
    )


if __name__ == "__main__":
    main()

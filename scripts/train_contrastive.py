"""Train the contrastive spectrum <-> fingerprint model.

    python scripts/train_contrastive.py --steps 200 --tiny          # CPU smoke test
    python scripts/train_contrastive.py --steps 30000 --out artifacts/models/v1   # GPU

Saves <out>/model.pt (state_dict) + <out>/config.json (encoder, sampler, preprocessing hash,
split hash, git commit) + <out>/log.jsonl. fp16 autocast on CUDA (T4/P100-compatible).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from casmi.candidates.library import SpectralLibrary
from casmi.models.data import ContrastiveSampler, SamplerConfig
from casmi.models.encoders import ContrastiveModel, EncoderConfig, info_nce


def to_torch(b: dict, device) -> dict:
    return {k: torch.from_numpy(np.asarray(v)).to(device, non_blocking=True) for k, v in b.items()}


def forward(model, b):
    s = model.spec(
        b["peaks"], b["mask"], b["adduct"], b["mode"], b["instrument"], b["ce"], b["precursor_mz"]
    )
    pos = model.mol(b["pos_fp"])
    bsz, k, nb = b["neg_fp"].shape
    neg = model.mol(b["neg_fp"].view(-1, nb)).view(bsz, k, -1)
    return s, pos, neg


@torch.no_grad()
def evaluate(model, sampler, device, n_batches=4) -> dict:
    """Holdout structures: top-1 accuracy of the positive among its own hard negatives."""
    model.eval()
    acc, loss = [], []
    for _ in range(n_batches):
        b = to_torch(sampler.batch(holdout=True), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            s, pos, neg = forward(model, b)
            loss.append(info_nce(s, pos, neg, model.scale()).item())
            sp = (s * pos).sum(-1, keepdim=True)
            sn = torch.einsum("bd,bkd->bk", s, neg)
            acc.append((sp > sn.max(-1, keepdim=True).values).float().mean().item())
    model.train()
    return {"holdout_loss": float(np.mean(loss)), "holdout_top1_vs_hard": float(np.mean(acc))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--fp", default="artifacts/db/fp_morgan2_2048.npy")
    ap.add_argument("--index", default="artifacts/train/index.npz")
    ap.add_argument("--out", default="artifacts/models/smoke")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-hard", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--tiny", action="store_true", help="small model for CPU smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = (
        EncoderConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, mol_hidden=256, d_emb=64)
        if args.tiny
        else EncoderConfig()
    )
    scfg = SamplerConfig(batch_size=args.batch, n_hard=args.n_hard, seed=args.seed)
    t0 = time.time()
    lib = SpectralLibrary(args.library)
    fp = np.load(args.fp, mmap_mode="r")
    sampler = ContrastiveSampler(lib, fp, args.index, scfg)
    print(
        f"data ready in {time.time() - t0:.0f}s: {len(sampler):,} train structures, "
        f"{len(sampler.hold_s):,} holdout; device {device}",
        flush=True,
    )

    model = ContrastiveModel(enc).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))
        ),
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lib_cfg = json.loads((Path(args.library) / "config.json").read_text())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    config = {
        "encoder": enc.to_dict(),
        "sampler": scfg.to_dict(),
        "args": vars(args),
        "preprocess_hash": lib_cfg["hash"],
        "preprocess": lib_cfg["preprocess"],
        "train_info": json.loads((Path(args.index).parent / "info.json").read_text()),
        "git_commit": commit,
        "n_params": n_params,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log = (out / "log.jsonl").open("w")

    model.train()
    t1, run_loss = time.time(), []
    for step in range(1, args.steps + 1):
        b = to_torch(sampler.batch(), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            s, pos, neg = forward(model, b)
            loss = info_nce(s, pos, neg, model.scale())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            rec = {
                "step": step,
                "loss": float(np.mean(run_loss)),
                "lr": sched.get_last_lr()[0],
                "scale": model.scale().item(),
                "s_per_step": (time.time() - t1) / step,
                **evaluate(model, sampler, device),
            }
            run_loss = []
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save(model.state_dict(), out / "model.pt")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()

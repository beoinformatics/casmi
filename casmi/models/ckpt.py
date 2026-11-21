"""Per-epoch checkpoints for the training scripts (user, 2026-11-21: always keep the latest and
the best model snapshot, so a stopped or crashed run loses nothing)."""

from __future__ import annotations

from pathlib import Path

import torch


def save_epoch(out: str, net, opt, epoch: int, metrics: dict, best: bool, **meta) -> None:
    """``<out stem>_last.pt``: state, optimizer, epoch, metrics (every epoch); ``out``: state and
    meta whenever the held-out metric improved (the script's final save may add more meta)."""
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    last = p.with_name(p.stem + "_last" + p.suffix)
    torch.save(
        {
            "state": net.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            **meta,
        },
        last,
    )
    if best:
        torch.save({"state": net.state_dict(), "epoch": epoch, "metrics": metrics, **meta}, p)

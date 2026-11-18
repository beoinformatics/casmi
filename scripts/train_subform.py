"""Train the substructure model (casmi.models.subform) on artifacts/subform.

    python scripts/train_subform.py --data artifacts/subform --steps 40000 --out artifacts/models/subform_v1

Losses: BCE on the molecule's Morgan bits, plus BCE on charged-fragment / neutral-piece bits for
peaks a depth-1 cleavage of the true structure explains (weight --frag-weight). Holdout = whole
scaffold families (prep_subform.py). Monitor every --eval-every steps: holdout molecule-bit BCE,
and retrieval of the true structure among up to 127 DB isomers of its ±10 ppm window, scored by
the Bernoulli log-likelihood of their fingerprints (top-1 / MRR; annotation with the true
formula, so slightly optimistic for candidates of other formulas). Checkpoints every eval
(``last.pt``) and the best by holdout MRR (``best.pt``); a rerun resumes from ``last.pt``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from casmi.models.subform import SubformConfig, SubformModel, bit_loglik

KEYS = ("mz", "it", "ok", "counts", "loss", "ion", "ppm", "n_alt", "frag")


def load(data: str):
    parts = sorted(glob.glob(f"{data}/part_*.npz"))
    cols = {k: [] for k in KEYS}
    frag_fp, off = [], 0
    for p in parts:
        z = np.load(p)
        for k in KEYS:
            a = z[k]
            if k == "frag":
                a = np.where(a >= 0, a + off, -1)
            cols[k].append(a)
        frag_fp.append(z["frag_fp"])
        off += len(z["frag_fp"])
    d = {k: np.concatenate(v) for k, v in cols.items()}
    d["frag_fp"] = np.concatenate(frag_fp)
    m = np.load(f"{data}/meta.npz")
    d.update({k: m[k] for k in m.files})
    return d


def unpack(x: np.ndarray, n: int) -> np.ndarray:
    return np.unpackbits(x, axis=-1)[..., :n]


class Batcher:
    def __init__(self, d, idx, cfg: SubformConfig, device, peak_dropout=0.0, seed=0):
        self.d, self.idx, self.cfg, self.dev = d, idx, cfg, device
        self.pd, self.rng = peak_dropout, np.random.default_rng(seed)

    def make(self, k: np.ndarray, train: bool):
        d, c = self.d, self.cfg
        b = {key: torch.from_numpy(np.ascontiguousarray(d[key][k])) for key in KEYS}
        if train and self.pd > 0:
            drop = self.rng.random(b["it"].shape) < self.pd
            base = b["it"].float().argmax(1)
            drop[np.arange(len(k)), base.numpy()] = False
            b["it"][torch.from_numpy(drop)] = 0
        for key in ("precursor_mz", "adduct", "mode", "instrument", "ce", "parent"):
            b[key] = torch.from_numpy(np.ascontiguousarray(d[key][k]))
        b["mol_bits"] = torch.from_numpy(unpack(d["fp_u"][d["sidx"][k]], c.mol_bits))
        fr = b["frag"].numpy()
        sel = fr >= 0
        if train and self.pd > 0:
            sel &= b["it"].numpy() > 0
        b["frag_sel"] = torch.from_numpy(sel)
        b["frag_bits"] = torch.from_numpy(unpack(d["frag_fp"][fr[sel]], 2 * c.frag_bits))
        out = {}
        for key, v in b.items():
            if v.dtype == torch.float16:
                v = v.float()
            if key in ("counts", "loss", "n_alt"):
                v = v.long()
            out[key] = v.to(self.dev, non_blocking=True)
        return out

    def sample(self, n: int):
        return self.make(np.sort(self.rng.choice(self.idx, n, replace=False)), train=True)


def losses(model, b, frag_weight):
    mol, frag = model(b)
    l_mol = F.binary_cross_entropy_with_logits(mol.float(), b["mol_bits"].float())
    if b["frag_sel"].any():
        fl = frag[b["frag_sel"]].float()
        l_frag = F.binary_cross_entropy_with_logits(fl, b["frag_bits"].float())
    else:
        l_frag = mol.new_zeros(())
    return l_mol + frag_weight * l_frag, l_mol, l_frag, mol


@torch.no_grad()
def evaluate(model, d, batcher, hold_idx, frag_weight, max_spec=4000, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    k = np.sort(rng.choice(hold_idx, min(max_spec, len(hold_idx)), replace=False))
    pos_of = {int(u): j for j, u in enumerate(d["hold_struct_u"])}
    lm, lf, rr = [], [], []
    for i in range(0, len(k), 256):
        kk = k[i : i + 256]
        b = batcher.make(kk, train=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=b["mz"].is_cuda):
            _, l_mol, l_frag, mol = losses(model, b, frag_weight)
        lm.append(float(l_mol))
        lf.append(float(l_frag))
        for r, s in enumerate(d["sidx"][kk]):
            j = pos_of.get(int(s))
            if j is None:
                continue
            ci = d["cand_idx"][j]
            ci = ci[ci >= 0]
            if len(ci) == 0:
                continue
            bits = np.concatenate([d["fp_u"][[s]], d["cand_fp"][ci]])
            bits = torch.from_numpy(unpack(bits, mol.shape[1])).float().to(mol.device)
            ll = bit_loglik(mol[r : r + 1].float(), bits.unsqueeze(0))[0]
            rank = int((ll[1:] > ll[0]).sum()) + 1
            rr.append(1.0 / rank)
    model.train()
    rr = np.array(rr)
    return {
        "hold_mol_bce": float(np.mean(lm)),
        "hold_frag_bce": float(np.mean(lf)),
        "hold_mrr": float(rr.mean()) if len(rr) else float("nan"),
        "hold_top1": float((rr == 1).mean()) if len(rr) else float("nan"),
        "n_rank": int(len(rr)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/subform")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--frag-weight", type=float, default=1.0)
    ap.add_argument("--peak-dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(args.data)
    hold = d["hold_u"][d["sidx"]]
    tr_idx, ho_idx = np.flatnonzero(~hold), np.flatnonzero(hold)
    print(
        f"{len(tr_idx):,} train / {len(ho_idx):,} holdout spectra, "
        f"{len(d['frag_fp']):,} fragment labels; loaded in {time.time() - t0:.0f}s",
        flush=True,
    )
    cfg = SubformConfig(d_model=args.d_model, n_layers=args.layers, d_ff=4 * args.d_model)
    model = SubformModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    step, best = 0, -1.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
        print(f"resumed at step {step}", flush=True)
    (out / "config.json").write_text(
        json.dumps({"model": cfg.to_dict(), "train": vars(args)}, indent=1)
    )
    batcher = Batcher(d, tr_idx, cfg, dev, args.peak_dropout, seed=args.seed + step)
    hbatch = Batcher(d, ho_idx, cfg, dev)
    log = open(out / "metrics.jsonl", "a")
    model.train()
    while step < args.steps:
        lr = (
            args.lr
            * min(1.0, (step + 1) / args.warmup)
            * 0.5
            * (1 + math.cos(math.pi * step / args.steps))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        b = batcher.sample(args.batch)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            loss, l_mol, l_frag, _ = losses(model, b, args.frag_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 100 == 0:
            print(
                f"step {step} loss {float(loss):.4f} mol {float(l_mol):.4f} frag {float(l_frag):.4f}"
                f" lr {lr:.2e} {time.time() - t0:.0f}s",
                flush=True,
            )
        timeout = args.max_minutes and time.time() - t0 > 60 * args.max_minutes
        if step % args.eval_every == 0 or step == args.steps or timeout:
            ev = evaluate(model, d, hbatch, ho_idx, args.frag_weight)
            ev.update(step=step, time=time.time() - t0)
            print("eval", json.dumps(ev), flush=True)
            log.write(json.dumps(ev) + "\n")
            log.flush()
            ck = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "best": max(best, ev["hold_mrr"]),
                "config": cfg.to_dict(),
            }
            torch.save(ck, out / "last.tmp")
            Path(out / "last.tmp").rename(out / "last.pt")
            if ev["hold_mrr"] > best:
                best = ev["hold_mrr"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": cfg.to_dict(),
                        "step": step,
                        "eval": ev,
                    },
                    out / "best.pt",
                )
        if timeout:
            break
    print(f"done: step {step}, best holdout MRR {best:.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

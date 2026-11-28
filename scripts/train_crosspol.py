"""Cross-polarity matcher: negative-mode spectrum vs positive-mode spectra of the same structure
(user idea, 2026-11-28). Shared SpectrumEncoder (casmi/models/encoders.py; the mode embedding
tells the polarities apart), InfoNCE: anchor = negative spectrum, positive = a positive spectrum of
the same structure, negatives = in-batch positives + K positive spectra of other structures in the
anchor's +-10 ppm mass window (the test-time situation: which library structure is it?).

Data: scripts/build_crosspol_pairs.py (validation structures excluded). Check per epoch on held-out
structures: answer's rank among window structures with positive spectra (score = max over a
structure's spectra), top-1 / MRR, higher better; same metric as scripts/crosspol_eval.py
(shifted cosine: top-1 0.57, MRR 0.72 on validation). Checkpoints every epoch (ckpt.save_epoch).

    python scripts/train_crosspol.py --tiny --epochs 1          # CPU smoke test
    python scripts/train_crosspol.py --out artifacts/models/crosspol_v1   # GPU
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.candidates.library import FRAGMENT_CARRIERS
from casmi.models import featurize as feat
from casmi.models.ckpt import save_epoch
from casmi.models.encoders import EncoderConfig, SpectrumEncoder, info_nce


def carriers_of(adduct_i: np.ndarray, mode_i: np.ndarray) -> np.ndarray:
    """(n, 2) fragment carriers per spectrum (first = usual case); adducts outside
    FRAGMENT_CARRIERS ("other") get +-H by polarity (mode_i 1 = negative)."""
    out = np.where(mode_i[:, None] == 1, -1.007276, 1.007276).repeat(2, 1).astype(np.float32)
    for i, name in enumerate(feat.ADDUCTS):
        c = FRAGMENT_CARRIERS.get(name)
        if c is not None:
            out[adduct_i == i] = (c[0], c[-1])
    return out


class Data:
    def __init__(self, path: str, n_peaks: int = 64, tiny: bool = False):
        d = pd.read_parquet(Path(path) / "rows.parquet")
        miss = d.precursor_mz.isna()  # 352 library rows: neutral mass +- proton
        d.loc[miss, "precursor_mz"] = d.mass[miss] + np.where(d.mode_i[miss] == 1, -1, 1) * 1.007276
        pk = np.load(Path(path) / "peaks.npz")
        self.mz, self.it, self.off = pk["mz"], pk["it"].astype(np.float32), pk["off"]
        self.d, self.P = d, n_peaks
        self.mass = d.mass.to_numpy()
        self.ik = pd.factorize(d.ik14)[0]
        pos = d.mode_i.to_numpy() == 0
        self.pos_rows = np.flatnonzero(pos)  # mass-sorted (rows.parquet is sorted by mass)
        self.pos_train = np.flatnonzero(pos & ~d.holdout.to_numpy())
        anchor = (d.role.to_numpy() == "pair") & (d.mode_i.to_numpy() == 1)
        self.train_anchor = np.flatnonzero(anchor & ~d.holdout.to_numpy())
        self.eval_anchor = np.flatnonzero(anchor & d.holdout.to_numpy())
        pr = np.flatnonzero(pos)
        self.pos_of = pd.Series(pr).groupby(self.ik[pr]).apply(np.asarray).to_dict()
        if tiny:
            self.train_anchor = self.train_anchor[:2000]
            self.eval_anchor = self.eval_anchor[:200]
        self.meta = {k: torch.tensor(d[k].to_numpy()) for k in ("adduct_i", "mode_i", "instrument")}
        self.ce = torch.tensor(d.ce.to_numpy(np.float32))
        self.prec = torch.tensor(d.precursor_mz.to_numpy(np.float32))
        self.carriers = torch.tensor(carriers_of(d.adduct_i.to_numpy(), d.mode_i.to_numpy()))

    def window(self, rows_sorted: np.ndarray, mass: float, ppm: float = 10.0) -> np.ndarray:
        m = self.mass[rows_sorted]
        lo, hi = np.searchsorted(m, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return rows_sorted[lo:hi]

    def tensors(self, rows: np.ndarray) -> dict:
        rows = np.asarray(rows)
        pk = np.zeros((len(rows), self.P, 2), np.float32)
        mask = np.zeros((len(rows), self.P), bool)
        for i, r in enumerate(rows):
            a, b = self.off[r], self.off[r + 1]
            n = min(b - a, self.P)
            pk[i, :n, 0], pk[i, :n, 1] = self.mz[a : a + n], self.it[a : a + n]
            mask[i, :n] = True
        t = torch.from_numpy(rows)
        return {"peaks": torch.from_numpy(pk), "mask": torch.from_numpy(mask),
                "adduct": self.meta["adduct_i"][t], "mode": self.meta["mode_i"][t],
                "instrument": self.meta["instrument"][t], "ce": self.ce[t],
                "precursor_mz": self.prec[t], "carriers": self.carriers[t]}  # fmt: skip

    def hard_negatives(self, r: int, k: int, rng) -> np.ndarray:
        w = self.window(self.pos_train, self.mass[r])
        w = w[self.ik[w] != self.ik[r]]
        if len(w) < k:  # pad with mass neighbours
            j = np.searchsorted(self.mass[self.pos_train], self.mass[r])
            nb = self.pos_train[max(0, j - 4 * k) : j + 4 * k]
            nb = nb[self.ik[nb] != self.ik[r]]
            w = np.concatenate([w, rng.choice(nb, min(len(nb), k - len(w)), replace=False)])
        return rng.choice(w, k, replace=len(w) < k)

    def batch(self, anchors: np.ndarray, k: int, rng) -> tuple[dict, dict, dict]:
        pos = np.array([rng.choice(self.pos_of[self.ik[a]]) for a in anchors])
        neg = np.stack([self.hard_negatives(a, k, rng) for a in anchors])
        return self.tensors(anchors), self.tensors(pos), self.tensors(neg.ravel())


def embed(net, data: Data, rows: np.ndarray, dev, bs: int = 1024) -> torch.Tensor:
    out = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for i in range(0, len(rows), bs):
            t = {k: v.to(dev) for k, v in data.tensors(rows[i : i + bs]).items()}
            out.append(net(**t).float())
    return torch.cat(out)


def evaluate(net, data: Data, dev) -> dict:
    """Held-out negative anchors vs all positive spectra in their window (any structure)."""
    net.eval()
    anchors = data.eval_anchor
    wins = [data.window(data.pos_rows, data.mass[a]) for a in anchors]
    need = np.unique(np.concatenate([*wins, anchors]))
    emb = embed(net, data, need, dev)
    idx = {r: i for i, r in enumerate(need)}
    top1, mrr, nst = [], [], []
    for a, w in zip(anchors, wins, strict=True):
        if not (data.ik[w] == data.ik[a]).any():
            continue
        s = np.nan_to_num((emb[[idx[r] for r in w]] @ emb[idx[a]]).cpu().numpy(), nan=-np.inf)
        per = pd.Series(s).groupby(data.ik[w]).max()
        rk = 1 + int((per.drop(data.ik[a]) >= per[data.ik[a]]).sum())  # ties count against
        top1.append(rk == 1)
        mrr.append(1 / rk if rk <= 25 else 0.0)
        nst.append(len(per))
    net.train()
    return {"top1": float(np.mean(top1)), "mrr": float(np.mean(mrr)), "n": len(top1),
            "random_top1": float(np.mean(1 / np.asarray(nst))),
            "median_structures": float(np.median(nst))}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/crosspol")
    ap.add_argument("--out", default="artifacts/models/crosspol_v1", help="dir (or .pt file)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--k", type=int, default=16, help="hard negatives per anchor")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--piece", action="store_true", help="v2: neutral-piece input (m/z - carrier)")
    a = ap.parse_args()
    if not a.out.endswith(".pt"):
        a.out = str(Path(a.out) / "model.pt")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    data = Data(a.data, tiny=a.tiny)
    cfg = (EncoderConfig(d_model=128, n_layers=2, d_ff=256, piece_input=a.piece) if a.tiny
           else EncoderConfig(piece_input=a.piece))  # fmt: skip
    net = SpectrumEncoder(cfg).to(dev)
    scale = torch.nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW([*net.parameters(), scale], lr=a.lr, weight_decay=0.01)
    steps = a.epochs * (len(data.train_anchor) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(steps, 1),
                                                pct_start=0.05)  # fmt: skip
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    print(f"train anchors {len(data.train_anchor):,}, eval anchors {len(data.eval_anchor):,}, "
          f"positive rows {len(data.pos_rows):,}, steps {steps:,}, {dev}", flush=True)  # fmt: skip
    log = Path(a.out).with_suffix(".jsonl")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m0 = evaluate(net, data, dev)
    print(f"epoch 0 (untrained) {m0}", flush=True)
    best, t0 = -1.0, time.time()
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(data.train_anchor)
        losses = []
        for i in range(len(order) // a.batch):
            x, p, n = data.batch(order[i * a.batch : (i + 1) * a.batch], a.k, rng)
            x, p, n = ({k: v.to(dev) for k, v in t.items()} for t in (x, p, n))
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                ex, epos = net(**x), net(**p)
                en = net(**n).view(len(ex), a.k, -1)
                loss = info_nce(ex, epos, en, scale.exp().clamp(max=100.0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if not np.isfinite(loss.item()):
                raise SystemExit(f"non-finite loss at epoch {ep} step {i}")
            losses.append(loss.item())
            if i % 200 == 0:
                print(f"  ep {ep} step {i} loss {np.mean(losses[-200:]):.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
        m = {"epoch": ep, "train_loss": float(np.mean(losses)), **evaluate(net, data, dev)}
        print(f"epoch {ep} {m}", flush=True)
        with open(log, "a") as f:
            f.write(json.dumps(m) + "\n")
        save_epoch(a.out, net, opt, ep, m, m["mrr"] > best, cfg=cfg.to_dict(), n_peaks=data.P)
        best = max(best, m["mrr"])


if __name__ == "__main__":
    main()

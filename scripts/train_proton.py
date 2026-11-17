"""Train the pairwise "who keeps the charge" model on labels from build_proton_labels.py.

    python scripts/train_proton.py --labels artifacts/proton/labels.parquet \
        --out artifacts/models/proton_v1 --epochs 6

Label per (spectrum, bridge bond): y = i_a / (i_a + i_b) (soft; the observed intensity share of
side A), weight = max(i_a, i_b). Holdout by Murcko scaffold of the parent molecule (no family
leak). Reports accuracy on the decisive rows (one side observed, the other not) against two
baselines: "the heavier side keeps the charge" and "the side with nitrogen keeps the charge".
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.models.proton import (  # noqa: E402
    ProtonAdditiveModel,
    ProtonConfig,
    ProtonModel,
    context,
    frag_fingerprint,
)


def fingerprints(smiles: pd.Series, cfg: ProtonConfig) -> np.ndarray:
    uniq = pd.unique(smiles)
    table = np.zeros((len(uniq), cfg.n_bits), np.uint8)
    for i, s in enumerate(uniq):
        table[i] = frag_fingerprint(s, cfg.n_bits, cfg.radius)
    idx = pd.Series(np.arange(len(uniq)), index=uniq)
    return table, idx[smiles].to_numpy()


def scaffold_of(smiles: pd.Series) -> np.ndarray:
    out = {}
    for s in pd.unique(smiles):
        try:
            m = Chem.MolFromSmiles(s)
            out[s] = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or s
        except Exception:
            out[s] = s
    return smiles.map(out).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="artifacts/proton/labels.parquet")
    ap.add_argument("--out", default="artifacts/models/proton_v1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-bits", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--additive", action="store_true", help="logit = f(A) - f(B): per-fragment basicity scale"
    )
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_parquet(args.labels)
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
    y = (df.i_a / (df.i_a + df.i_b)).to_numpy(np.float32)
    w = np.maximum(df.i_a, df.i_b).to_numpy(np.float32)
    cfg = ProtonConfig(n_bits=args.n_bits, hidden=args.hidden)
    table, ia = fingerprints(df.frag_a, cfg)
    table_b, ib = fingerprints(df.frag_b, cfg)
    ctx = np.stack(
        [context(m, o, c) for m, o, c in zip(df["mode"], df.bond_order, df.ce, strict=True)]
    )
    scaf = scaffold_of(df.smiles)
    fams = pd.unique(scaf)
    hold_f = set(fams[rng.random(len(fams)) < args.holdout])
    hold = np.array([s in hold_f for s in scaf])
    decisive = ((df.i_a >= 0.01) ^ (df.i_b >= 0.01)).to_numpy()
    print(
        f"{len(df):,} rows, {len(fams):,} scaffold families, holdout {hold.sum():,}; decisive"
        f" {decisive.mean():.2f}; prepared in {time.time() - t0:.0f}s; device {device}",
        flush=True,
    )

    model = (ProtonAdditiveModel(cfg) if args.additive else ProtonModel(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    tr = np.flatnonzero(~hold)
    T = {
        "a": torch.from_numpy(table),
        "b": torch.from_numpy(table_b),
        "ia": torch.from_numpy(ia),
        "ib": torch.from_numpy(ib),
        "ctx": torch.from_numpy(ctx),
        "y": torch.from_numpy(y),
        "w": torch.from_numpy(w),
    }

    def batch(idx):
        idx = torch.from_numpy(idx)
        fa = T["a"][T["ia"][idx]].float().to(device)
        fb = T["b"][T["ib"][idx]].float().to(device)
        return fa, fb, T["ctx"][idx].to(device), T["y"][idx].to(device), T["w"][idx].to(device)

    def evaluate(mask) -> dict:
        model.eval()
        idx = np.flatnonzero(mask)
        logits = []
        with torch.no_grad():
            for s in range(0, len(idx), 16384):
                fa, fb, c, _, _ = batch(idx[s : s + 16384])
                logits.append(model(fa, fb, c).cpu().numpy())
        p = 1 / (1 + np.exp(-np.concatenate(logits))) if logits else np.zeros(0)
        yy, dec = y[idx], decisive[idx]
        acc = float(np.mean((p[dec] > 0.5) == (yy[dec] > 0.5))) if dec.any() else float("nan")
        heavier = (df.mass_a.to_numpy()[idx] > df.mass_b.to_numpy()[idx])[dec]
        n_a = (df.frag_a.str.contains("N").to_numpy()[idx])[dec]
        n_b = (df.frag_b.str.contains("N").to_numpy()[idx])[dec]
        rule = n_a ^ n_b
        model.train()
        return {
            "acc": acc,
            "acc_heavier": float(np.mean(heavier == (yy[dec] > 0.5))),
            "acc_nitrogen": float(np.mean((n_a == (yy[dec] > 0.5))[rule])) if rule.any() else None,
            "n_decisive": int(dec.sum()),
        }

    print("holdout before training:", evaluate(hold), flush=True)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(tr)
        tot, n = 0.0, 0
        for s in range(0, len(perm), args.batch):
            fa, fb, c, yy, ww = batch(perm[s : s + args.batch])
            loss = (loss_fn(model(fa, fb, c), yy) * ww).sum() / ww.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(yy)
            n += len(yy)
        ev = evaluate(hold)
        print(json.dumps({"epoch": ep, "loss": tot / max(n, 1), **ev}), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "model": cfg.to_dict(),
                "additive": args.additive,
                "train": vars(args),
                "holdout": ev,
                "n_rows": len(df),
            },
            indent=2,
        )
    )
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

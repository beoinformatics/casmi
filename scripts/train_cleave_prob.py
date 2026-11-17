"""Train the cleavage-probability model (track 4 step 2) on labels from
build_proton_labels.py --all (every depth-1 cleavage of every sampled spectrum, observed or not).

    python scripts/train_cleave_prob.py --labels artifacts/cleave/labels_all.parquet \
        --out artifacts/models/cleave_v1 --epochs 4

Targets per (spectrum, bridge bond): observed = max(i_a, i_b) >= 0.01 (BCE), and for observed rows
log1p(100 * max(i_a, i_b)) (MSE), both as a function of the two fragment fingerprints, the bond
order, the ion mode and the collision energy. Holdout by Murcko scaffold of the parent molecule.
Baseline for the observed/not decision: the base rate, and "single bonds to a heteroatom".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_proton import fingerprints, scaffold_of  # noqa: E402

from casmi.models.proton import (  # noqa: E402
    CleavageProbModel,
    CoupledLabilityModel,
    LabilityModel,
    ProtonAdditiveModel,
    ProtonConfig,
    context,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="artifacts/cleave/labels_all.parquet")
    ap.add_argument("--out", default="artifacts/models/cleave_v1")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-bits", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--parametric",
        action="store_true",
        help="LabilityModel: barrier per bond + temperature(CE)",
    )
    ap.add_argument(
        "--coupled",
        default="",
        help="ProtonAdditiveModel dir: LabilityModel whose barrier is coupled to the basicities",
    )
    ap.add_argument(
        "--holdout-ce",
        type=float,
        default=-1.0,
        help="also hold out every row within +-5 eV of this collision energy (CE transfer test)",
    )
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_parquet(
        args.labels,
        columns=["smiles", "mode", "ce", "bond_order", "frag_a", "frag_b", "i_a", "i_b"],
    )
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
    inten = np.maximum(df.i_a, df.i_b).to_numpy(np.float32)
    obs = (inten >= 0.01).astype(np.float32)
    y_int = np.log1p(100.0 * inten).astype(np.float32)
    cfg = ProtonConfig(n_bits=args.n_bits, hidden=args.hidden)
    table_a, ia = fingerprints(df.frag_a, cfg)
    table_b, ib = fingerprints(df.frag_b, cfg)
    ctx = np.stack(
        [context(m, o, c) for m, o, c in zip(df["mode"], df.bond_order, df.ce, strict=True)]
    )
    scaf = scaffold_of(df.smiles)
    fams = pd.unique(scaf)
    hold_f = set(fams[rng.random(len(fams)) < args.holdout])
    hold = np.array([s in hold_f for s in scaf])
    hetero = (df.frag_a.str.contains(r"[NOSP]") | df.frag_b.str.contains(r"[NOSP]")).to_numpy()
    ce_hold = np.zeros(len(df), bool)
    if args.holdout_ce >= 0:
        ce_hold = (np.abs(df.ce.to_numpy(float) - args.holdout_ce) <= 5.0) & ~hold
        print(f"CE transfer test: {ce_hold.sum():,} rows at {args.holdout_ce} +- 5 eV held out")
    print(
        f"{len(df):,} cleavages, observed rate {obs.mean():.3f}, {len(fams):,} scaffold families,"
        f" holdout {hold.sum():,}; prepared in {time.time() - t0:.0f}s; device {device}",
        flush=True,
    )

    if args.coupled:
        bcfg = ProtonConfig(**json.loads((Path(args.coupled) / "config.json").read_text())["model"])
        if bcfg.n_bits != cfg.n_bits:
            raise SystemExit("--coupled basicity model must use the same --n-bits")
        bas = ProtonAdditiveModel(bcfg)
        bas.load_state_dict(torch.load(Path(args.coupled) / "model.pt", map_location="cpu"))
        model = CoupledLabilityModel(bas.eval(), cfg).to(device)
    else:
        model = (LabilityModel(cfg) if args.parametric else CleavageProbModel(cfg)).to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    T = {
        "a": torch.from_numpy(table_a),
        "b": torch.from_numpy(table_b),
        "ia": torch.from_numpy(ia),
        "ib": torch.from_numpy(ib),
        "ctx": torch.from_numpy(ctx),
        "obs": torch.from_numpy(obs),
        "yi": torch.from_numpy(y_int),
    }

    def batch(idx):
        idx = torch.from_numpy(idx)
        fa = T["a"][T["ia"][idx]].float().to(device)
        fb = T["b"][T["ib"][idx]].float().to(device)
        return fa, fb, T["ctx"][idx].to(device), T["obs"][idx].to(device), T["yi"][idx].to(device)

    def evaluate(mask) -> dict:
        model.eval()
        idx = np.flatnonzero(mask)
        outs = []
        with torch.no_grad():
            for s in range(0, len(idx), 16384):
                fa, fb, c, _, _ = batch(idx[s : s + 16384])
                outs.append(model(fa, fb, c).cpu().numpy())
        o = np.concatenate(outs) if outs else np.zeros((0, 2))
        p = 1 / (1 + np.exp(-o[:, 0]))
        yy = obs[idx]
        # ranking quality of the observed/not decision: AUC by rank statistic
        order = np.argsort(p)
        ranks = np.empty(len(p))
        ranks[order] = np.arange(1, len(p) + 1)
        n1, n0 = yy.sum(), len(yy) - yy.sum()
        auc = float((ranks[yy > 0].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
        bce = float(np.mean(-(yy * np.log(p + 1e-7) + (1 - yy) * np.log(1 - p + 1e-7))))
        base = float(
            np.mean(-(yy * np.log(yy.mean() + 1e-7) + (1 - yy) * np.log(1 - yy.mean() + 1e-7)))
        )
        ob = yy > 0
        mse = float(np.mean((o[ob, 1] - y_int[idx][ob]) ** 2)) if ob.any() else None
        model.train()
        return {
            "auc": auc,
            "bce": bce,
            "bce_base_rate": base,
            "mse_int": mse,
            "n": int(len(idx)),
            "hetero_rule_acc": float(np.mean(hetero[idx] == (yy > 0))),
        }

    tr = np.flatnonzero(~hold & ~ce_hold)
    print("holdout before training:", evaluate(hold), flush=True)
    bce_fn = torch.nn.BCEWithLogitsLoss()
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(tr)
        tot, n = 0.0, 0
        for s in range(0, len(perm), args.batch):
            fa, fb, c, yo, yi = batch(perm[s : s + args.batch])
            out = model(fa, fb, c)
            loss = bce_fn(out[:, 0], yo)
            if yo.sum() > 0:
                loss = loss + 0.5 * (((out[:, 1] - yi) ** 2) * yo).sum() / yo.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(yo)
            n += len(yo)
        ev = evaluate(hold)
        print(json.dumps({"epoch": ep, "loss": tot / max(n, 1), **ev}), flush=True)
        if ce_hold.any():
            print(json.dumps({"epoch": ep, "ce_transfer": evaluate(ce_hold)}), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(
        json.dumps(
            {"model": cfg.to_dict(), "train": vars(args), "holdout": ev, "n_rows": len(df)},
            indent=2,
        )
    )
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

"""Train the parent-aware fragment appearance model (casmi.models.fragapp) on per-molecule
fragment events (scripts/build_fragment_events.py) and compare with the bond model and the
piece-only network on held-out molecules.

Loss: weighted binary cross-entropy with soft labels y (1 clean, 1/c shared, 0 unobserved;
weights undo the negative sampling). Held out: 10 % of molecules by ik14 hash. Reported:
  - weighted cross-entropy: constant rate, bond model (logistic on log weight share, depth,
    polarity), piece-only network (artifacts/models/fragcorr_gnn_b0), this model
  - within-spectrum AUC: does the prediction rank a spectrum's observed pieces (y = 1) above its
    unobserved ones? (averaged over spectra; the quantity that matters for the physics scorer)

  python scripts/train_fragapp.py --out artifacts/models/fragapp_v1/model.pt
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from casmi.models.ckpt import save_epoch
from casmi.models.fragapp import (
    FragAppearance,
    SlotAppearance,
    context,
    fragment_masks,
    mol_graph,
)


def held_out(ik: str) -> bool:
    return int(hashlib.md5(ik.encode()).hexdigest()[:8], 16) / 2**32 < 0.1


def wbce(y, p, w) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def spectrum_auc(rows: pd.DataFrame, score: np.ndarray) -> float:
    """Mean over spectra of the weighted AUC of clean positives vs unobserved negatives."""
    d = rows.assign(s=score)
    out = []
    for _, g in d.groupby("row"):
        pos, neg = g[g.y >= 0.999], g[g.y == 0]
        if not len(pos) or not len(neg):
            continue
        s_neg = np.sort(neg.s.to_numpy())
        o = np.argsort(neg.s.to_numpy())
        cw = np.concatenate([[0.0], np.cumsum(neg.weight.to_numpy()[o])])
        lo = np.searchsorted(s_neg, pos.s.to_numpy(), side="left")
        hi = np.searchsorted(s_neg, pos.s.to_numpy(), side="right")
        below = cw[lo] + 0.5 * (cw[hi] - cw[lo])
        out.append(float(below.mean() / cw[-1]))
    return float(np.mean(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents")
    ap.add_argument("--piece", default="artifacts/models/fragcorr_gnn_b0/model.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--mols", type=int, default=16, help="molecules per batch")
    ap.add_argument("--rows", type=int, default=256, help="fragment rows per molecule and batch")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--readout", default="groups", choices=["groups", "slot"])
    ap.add_argument("--out", default="artifacts/models/fragapp_v1/model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    cols = ["ik14", "row", "pol", "x", "depth", "atoms", "ident", "w_share", "y", "weight"]
    d = pd.concat(
        pq.read_table(f, columns=cols).to_pandas(types_mapper=pd.ArrowDtype)
        for f in sorted(glob.glob(f"{a.events}/events/part_*.parquet"))
    ).reset_index(drop=True)
    for c in ("x", "w_share", "y", "weight"):
        d[c] = d[c].astype(float)
    d["depth"] = d.depth.astype(int)
    mols = pd.read_parquet(f"{a.events}/molecules.parquet").set_index("ik14").smiles
    graphs = {}
    for ik in d.ik14.unique():
        g = mol_graph(mols[ik])
        if g is not None:
            graphs[ik] = g
    d = d[d.ik14.isin(graphs)].reset_index(drop=True)
    by_mol = d.groupby("ik14").indices
    test = {ik for ik in by_mol if held_out(ik)}
    train_mols = [ik for ik in by_mol if ik not in test]
    print(
        f"{len(d)} rows, {len(by_mol)} molecules ({len(test)} held out), "
        f"weighted positive rate {(d.y * d.weight).sum() / d.weight.sum():.4f} "
        f"({time.time() - t0:.0f} s)",
        flush=True,
    )
    net = SlotAppearance() if a.readout == "slot" else FragAppearance()
    print(f"readout {a.readout}: {sum(p.numel() for p in net.parameters())} parameters")
    rate = (d.y * d.weight).sum() / d.weight.sum()
    with torch.no_grad():
        net.head[-1].bias.fill_(float(np.log(rate / (1 - rate))))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    atoms_col = d.atoms.to_numpy()
    tens = {
        ik: (torch.from_numpy(g[0]), torch.from_numpy(g[1]), torch.from_numpy(g[2]))
        for ik, g in graphs.items()
    }

    def mol_logits(ik, idx):
        at, ed, bo = tens[ik]
        h = net.atom_states(at, ed, bo)
        lists = [np.fromiter(map(int, s.split(",")), int) for s in atoms_col[idx]]
        masks = torch.from_numpy(fragment_masks(graphs[ik][3], lists))
        n = graphs[ik][0].shape[0]
        ctx = context(
            d.depth.to_numpy()[idx],
            (d.pol.to_numpy()[idx] == "+"),
            d.x.to_numpy()[idx],
            [len(x) / n for x in lists],
        )
        if a.readout == "slot":
            adj = torch.from_numpy(graphs[ik][3].astype(np.float32))
            return net.readout(h, masks, torch.from_numpy(ctx), adj)
        return net.readout(h, masks, torch.from_numpy(ctx))

    def predict(mol_list, chunk=2048):
        net.eval()
        out = np.zeros(len(d))
        with torch.no_grad():
            for ik in mol_list:
                idx = by_mol[ik]
                for b in range(0, len(idx), chunk):
                    j = idx[b : b + chunk]
                    out[j] = torch.sigmoid(mol_logits(ik, j)).numpy()
        return out

    te_idx = np.concatenate([by_mol[ik] for ik in sorted(test)])
    Y, W = d.y.to_numpy(), d.weight.to_numpy()
    rng = np.random.default_rng(0)
    best, best_state, best_ep, stale = np.inf, None, 0, 0
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(train_mols))
        tot, tw, te0 = 0.0, 0.0, time.time()
        for b in range(0, len(order), a.mols):
            loss_sum, w_sum = 0.0, 0.0
            for k in order[b : b + a.mols]:
                ik = train_mols[k]
                idx = by_mol[ik]
                if len(idx) > a.rows:
                    idx = rng.choice(idx, a.rows, replace=False)
                lg = mol_logits(ik, idx)
                y = torch.from_numpy(Y[idx]).float()
                w = torch.from_numpy(W[idx]).float()
                bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, y, reduction="none")
                loss_sum = loss_sum + (w * bce).sum()
                w_sum += float(w.sum())
            loss = loss_sum / max(w_sum, 1e-9)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * w_sum
            tw += w_sum
        sched.step()
        p = predict(sorted(test))
        ce = wbce(Y[te_idx], p[te_idx], W[te_idx])
        mark = ""
        if ce < best - 1e-5:
            best, best_ep, stale = ce, ep + 1, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
            mark = " *"
        else:
            stale += 1
        print(
            f"  epoch {ep + 1}: train CE {tot / tw:.4f}  held-out CE {ce:.4f}{mark}  "
            f"({time.time() - te0:.0f} s)",
            flush=True,
        )
        save_epoch(a.out, net, opt, ep + 1, {"ce": ce}, best=mark != "")
        if stale >= a.patience:
            print("  early stop")
            break
    net.load_state_dict(best_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "epoch": best_ep, "readout": a.readout}, a.out)
    p = predict(sorted(test))
    te = d.iloc[te_idx]
    y, w = Y[te_idx], W[te_idx]

    # baselines: constant; bond model = logistic on log weight share + depth + polarity
    tr_idx = np.setdiff1d(np.arange(len(d)), te_idx)
    sub = rng.choice(tr_idx, min(len(tr_idx), 500_000), replace=False)

    def feats(ix):
        return torch.tensor(
            np.stack(
                [
                    np.log(np.maximum(d.w_share.to_numpy()[ix], 1e-12)),
                    d.depth.to_numpy()[ix] >= 2,
                    d.pol.to_numpy()[ix] == "+",
                    np.ones(len(ix)),
                ],
                1,
            ),
            dtype=torch.float32,
        )

    lr_w = torch.zeros(4, requires_grad=True)
    lbfgs = torch.optim.LBFGS([lr_w], max_iter=200)
    Xs, ys, ws = feats(sub), torch.tensor(Y[sub]).float(), torch.tensor(W[sub]).float()

    def closure():
        lbfgs.zero_grad()
        lo = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                Xs @ lr_w, ys, weight=ws, reduction="sum"
            )
            / ws.sum()
        )
        lo.backward()
        return lo

    lbfgs.step(closure)
    p_bond = torch.sigmoid(feats(te_idx) @ lr_w.detach()).numpy()
    # piece-only network (whole-weight mode): rate per spectrum = exp(g)
    p_piece = None
    if Path(a.piece).exists():
        from casmi.models.peakprofile import GraphStore, PieceGNN
        from casmi.models.peakprofile import context as pctx

        ck = torch.load(a.piece, map_location="cpu", weights_only=False)
        pn = PieceGNN(out_dim=1)
        pn.load_state_dict(ck["state"])
        pn.eval()
        uid, inv = np.unique(te.ident.astype(str).to_numpy(), return_inverse=True)
        gs = GraphStore(list(uid))
        nh = np.array([len(s.split(",")) for s in te.atoms.astype(str)])
        c = torch.from_numpy(
            pctx(te.depth.to_numpy(), te.pol.astype(str).to_numpy(), np.zeros(len(te), int), nh)
        )
        g = np.zeros(len(te))
        with torch.no_grad():
            for b in range(0, len(te), 8192):
                r = np.arange(b, min(b + 8192, len(te)))
                u, gsel = np.unique(inv[r], return_inverse=True)
                g[r] = pn(gs.batch(u), c[r], torch.from_numpy(gsel))[:, 0].numpy()
        p_piece = np.clip(np.exp(g), 1e-6, 1 - 1e-6)
    rows = [
        ("constant rate", np.full(len(te), (y * w).sum() / w.sum())),
        ("bond model (logistic on weight share)", p_bond),
        ("piece-only network", p_piece),
        ("parent-aware network (this model)", p[te_idx]),
    ]
    print(f"\nheld-out molecules {len(test)}, rows {len(te)}, best epoch {best_ep}")
    print(f"{'predictor':42s} {'weighted CE':>12s} {'AUC within spectrum':>20s}")
    for name, pr in rows:
        if pr is None:
            continue
        print(f"{name:42s} {wbce(y, pr, w):12.4f} {spectrum_auc(te, pr):20.3f}")


if __name__ == "__main__":
    main()

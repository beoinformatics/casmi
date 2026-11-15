"""Train the fragment-propensity GNN on peak pairs from scripts/assign_fragments.py output.

    python scripts/train_propensity.py --data artifacts/fragments_small --epochs 10 \
        --out artifacts/models/propensity_small

Easy regime first (user, 2026-11-15): depth <= 1 fragments, unambiguous assignment (n_alt == 1),
[f+H]/[f-H] ions, |H shift| <= 2, and pairs whose areas differ by >= --min-ratio. Split by
structure. Reports pairwise ordering accuracy against trivial baselines (lower depth wins,
heavier fragment wins) so ">90 % on easy cases" has a reference.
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
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.models.propensity import (  # noqa: E402
    N_PAIR_FEAT,
    PropensityConfig,
    PropensityModel,
    mol_graph,
    pair_features,
)

ADDUCT_IDS = {"[M+H]+": 0, "[M-H]-": 1, "[M+Na]+": 2, "[M+NH4]+": 3, "[M+K]+": 4}


def load_easy(data: Path, min_ratio: float, max_pairs: int, seed: int, ce_of=None):
    a = pd.read_parquet(data / "assignments")
    a = a[(a.depth <= 1) & (a.n_alt == 1) & (a.ion == 0) & (a.h_shift.abs() <= 2)]
    fr = pd.read_parquet(data / "fragments.parquet")[["ik14", "frag_id", "mass", "atoms"]]
    st = pd.read_parquet(data / "structures.parquet").set_index("ik14").smiles
    a = a.merge(fr, on=["ik14", "frag_id"], how="inner")
    a = a.drop_duplicates(["row", "frag_id"]).sort_values(["row", "peak_idx"], kind="stable")
    a = a[a.ik14.isin(st.index)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    cols = {c: a[c].to_numpy() for c in ("ik14", "adduct", "frag_id", "depth", "h_shift", "mass")}
    inten, atoms = a.intensity.to_numpy(), a.atoms.to_numpy()
    spectra = []
    for row, idx in a.groupby("row", sort=False).indices.items():
        if len(idx) < 2:
            continue
        li = np.log(inten[idx])
        ii, jj = np.triu_indices(len(idx), k=1)
        diff = li[ii] - li[jj]
        keep = np.abs(diff) >= np.log(min_ratio)
        ii, jj, diff = ii[keep], jj[keep], diff[keep]
        if len(ii) == 0:
            continue
        if len(ii) > max_pairs:
            sel = rng.choice(len(ii), max_pairs, replace=False)
            ii, jj, diff = ii[sel], jj[sel], diff[sel]
        ik = cols["ik14"][idx[0]]
        spectra.append(
            {
                "ik14": ik,
                "row": int(row),
                "smiles": st[ik],
                "adduct": cols["adduct"][idx[0]],
                "ce": float(ce_of[row]) if ce_of is not None else -1.0,
                "frag_id": cols["frag_id"][idx],
                "depth": cols["depth"][idx],
                "h": cols["h_shift"][idx],
                "mass": cols["mass"][idx],
                "atoms": [np.asarray(x, dtype=int) for x in atoms[idx]],
                "pairs": (ii, jj, diff.astype(np.float32)),
            }
        )
    return spectra


class Batcher:
    def __init__(self, spectra, batch_size: int, seed: int = 0):
        self.spectra, self.bs = spectra, batch_size
        self.rng = np.random.default_rng(seed)
        self.graphs: dict[str, tuple] = {}

    def graph(self, smiles):
        if smiles not in self.graphs:
            self.graphs[smiles] = mol_graph(smiles)
        return self.graphs[smiles]

    def batches(self, shuffle: bool):
        order = self.rng.permutation(len(self.spectra)) if shuffle else np.arange(len(self.spectra))
        for s in range(0, len(order), self.bs):
            items = [self.spectra[i] for i in order[s : s + self.bs]]
            yield self.collate(items)

    def collate(self, items):
        graphs = [self.graph(it["smiles"]) for it in items]
        n_max = max(g[0].shape[0] for g in graphs)
        p_max = max(len(it["pairs"][0]) for it in items)
        B = len(items)
        x = np.zeros((B, n_max, graphs[0][0].shape[1]), np.float32)
        adj = np.zeros((B, graphs[0][1].shape[0], n_max, n_max), np.float32)
        nm = np.zeros((B, n_max), np.float32)
        ma = np.zeros((B, p_max, n_max), np.float32)
        mb = np.zeros((B, p_max, n_max), np.float32)
        pf = np.zeros((B, p_max, N_PAIR_FEAT), np.float32)
        y = np.zeros((B, p_max), np.float32)
        pm = np.zeros((B, p_max), np.float32)
        add = np.zeros(B, np.int64)
        for b, (it, (gx, gadj)) in enumerate(zip(items, graphs, strict=True)):
            n = gx.shape[0]
            x[b, :n], adj[b, :, :n, :n], nm[b, :n] = gx, gadj, 1
            add[b] = ADDUCT_IDS.get(it["adduct"], len(ADDUCT_IDS))
            adj_any = gadj.sum(0) > 0
            masks = []
            for atoms in it["atoms"]:
                m = np.zeros(n, bool)
                m[np.asarray(atoms, dtype=int)] = True
                masks.append(m)
            ii, jj, diff = it["pairs"]
            for p, (i, j) in enumerate(zip(ii, jj, strict=True)):
                ma[b, p, :n], mb[b, p, :n] = masks[i], masks[j]
                pf[b, p] = pair_features(
                    masks[i],
                    masks[j],
                    adj_any,
                    int(it["h"][i]),
                    int(it["h"][j]),
                    int(it["depth"][i]),
                    int(it["depth"][j]),
                    float(it["mass"][i]),
                    float(it["mass"][j]),
                    it["ce"],
                )
                y[b, p], pm[b, p] = diff[p], 1
        t = torch.from_numpy
        return t(x), t(adj), t(nm), t(ma), t(mb), t(pf), t(add), t(y), t(pm)


def evaluate(model, batcher, device) -> dict[str, float]:
    model.eval()
    correct = total = 0
    base_depth = base_mass = 0
    abs_err = 0.0
    with torch.no_grad():
        for x, adj, nm, ma, mb, pf, add, y, pm in batcher.batches(shuffle=False):
            pred = model(*(t.to(device) for t in (x, adj, nm, ma, mb, pf, add))).cpu()
            m = pm > 0
            correct += int(((pred > 0) == (y > 0))[m].sum())
            total += int(m.sum())
            abs_err += float((pred - y).abs()[m].sum())
            # baselines from the pair features: depth (cols 2,3), log mass (cols 4,5)
            d_a, d_b = pf[..., 2], pf[..., 3]
            base_depth += int(((d_a < d_b) == (y > 0))[m & (d_a != d_b)].sum())
            base_mass += int(((pf[..., 4] > pf[..., 5]) == (y > 0))[m].sum())
    return {
        "pair_acc": correct / max(1, total),
        "mae_log_ratio": abs_err / max(1, total),
        "baseline_heavier_wins": base_mass / max(1, total),
        "baseline_lower_depth_wins(decided only)": base_depth / max(1, total),
        "n_pairs": total,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/fragments_small")
    ap.add_argument("--out", default="artifacts/models/propensity_small")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--min-ratio", type=float, default=2.0)
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--max-spectra", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ce", default="", help="train.parquet path to read collision energies")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    ce_of = None
    if args.ce:
        from casmi.candidates.learned import ce_instrument_columns

        ce_of, _ = ce_instrument_columns(args.ce)
    spectra = load_easy(Path(args.data), args.min_ratio, args.max_pairs, args.seed, ce_of)
    rng = np.random.default_rng(args.seed)
    if args.max_spectra and len(spectra) > args.max_spectra:
        spectra = [spectra[i] for i in rng.choice(len(spectra), args.max_spectra, replace=False)]
    iks = np.array(sorted({s["ik14"] for s in spectra}))
    hold = set(rng.choice(iks, int(len(iks) * args.holdout), replace=False))
    tr = [s for s in spectra if s["ik14"] not in hold]
    va = [s for s in spectra if s["ik14"] in hold]
    n_pairs = sum(len(s["pairs"][0]) for s in spectra)
    print(
        f"{len(spectra)} spectra, {len(iks)} structures, {n_pairs} pairs; train {len(tr)} /"
        f" holdout {len(va)} spectra; loaded in {time.time() - t0:.0f}s; device {device}",
        flush=True,
    )

    cfg = PropensityConfig(hidden=args.hidden, layers=args.layers)
    model = PropensityModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.HuberLoss(delta=1.0, reduction="none")
    btr, bva = Batcher(tr, args.batch_size, args.seed), Batcher(va, args.batch_size)
    print("before training:", evaluate(model, bva, device), flush=True)
    log = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t1, tot, n = time.time(), 0.0, 0
        for x, adj, nm, ma, mb, pf, add, y, pm in btr.batches(shuffle=True):
            x, adj, nm, ma, mb, pf, add, y, pm = (
                t.to(device) for t in (x, adj, nm, ma, mb, pf, add, y, pm)
            )
            pred = model(x, adj, nm, ma, mb, pf, add)
            loss = (loss_fn(pred, y) * pm).sum() / pm.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * int(pm.sum())
            n += int(pm.sum())
        sched.step()
        ev = evaluate(model, bva, device)
        rec = {"epoch": ep, "train_loss": tot / max(1, n), **ev, "s": time.time() - t1}
        log.append(rec)
        print(
            f"epoch {ep}: loss {rec['train_loss']:.3f} | holdout pair acc {ev['pair_acc']:.3f}"
            f" (heavier-wins {ev['baseline_heavier_wins']:.3f}) MAE {ev['mae_log_ratio']:.3f}"
            f" | {rec['s']:.0f}s",
            flush=True,
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "model": cfg.to_dict(),
                "args": vars(args),
                "adduct_ids": ADDUCT_IDS,
                "n_params": sum(p.numel() for p in model.parameters()),
                "final": log[-1] if log else None,
            },
            indent=1,
        )
    )
    pd.DataFrame(log).to_json(out / "log.jsonl", orient="records", lines=True)
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

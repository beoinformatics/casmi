"""Train the bond-stability GNN (casmi/models/bondgnn.py) on per-molecule cleavage counts.

Data: scripts/build_bond_events.py output (built here into --events if missing, e.g. on a pod).
Split: 10 % of structures held out (molecules.parquet "split"). Loss: binomial NLL per
observation, P = c_kind + (1 - c_kind) q, q = q_b (bridge) or q_i q_j (ring opening), x = the
x-bin centre (events with unknown CE dropped).

Baseline on the same held-out events: the bond-key table with fitted barriers
(scripts/fit_bond_barriers.py), refitted here on the training molecules only. The table's ring
event probability is sqrt(r_i r_j), as the count model weighs a ring opening.

    python scripts/train_bond_gnn.py --out artifacts/models/bondgnn_v1 --events /tmp/bond_events
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bond_events import build  # noqa: E402
from fit_bond_barriers import bin_centres, fit_kind, p_obs  # noqa: E402

from casmi.bondtable import LEVELS, bond_keys  # noqa: E402
from casmi.models.bondgnn import BondGNN, BondGNNConfig, bond_graph, collate  # noqa: E402

RDLogger.DisableLog("rdApp.*")
XC = bin_centres()


def load(events_dir: str):
    mols = pd.read_parquet(Path(events_dir) / "molecules.parquet")
    ev = pd.read_parquet(Path(events_dir) / "events.parquet")
    ev = ev[ev.x_bin >= 0].sort_values("mol").reset_index(drop=True)
    starts = np.searchsorted(ev.mol.to_numpy(), mols.mol.to_numpy())
    ends = np.searchsorted(ev.mol.to_numpy(), mols.mol.to_numpy(), side="right")
    span = {m: (s, e) for m, s, e in zip(mols.mol, starts, ends, strict=True) if e > s}
    return mols, ev, span


def table_baseline(mols, ev, graphs_ok) -> dict:
    """Bond-key table + barriers fitted on train molecules; NLL on holdout events."""
    t0 = time.time()
    smi = dict(zip(mols.mol, mols.smiles, strict=True))
    split = dict(zip(mols.mol, mols.split, strict=True))
    keys_of: dict[int, list] = {}

    def keys(m):
        if m not in keys_of:
            keys_of[m] = bond_keys(Chem.MolFromSmiles(smi[m]))
        return keys_of[m]

    acc: dict = {}
    tr = ev[ev.mol.map(split).eq("train") & ev.mol.isin(graphs_ok)]
    for m, kind, b1, b2, xb, n, k in tr.itertuples(index=False):
        ks = keys(m)
        for b in (b1, b2) if b2 >= 0 else (b1,):
            for lv, key in zip(LEVELS, ks[b], strict=True):
                a = acc.setdefault((kind, lv, key, xb), [0, 0])
                a[0] += n
                a[1] += k
    rows = [(kd, lv, key, xb, n, k) for (kd, lv, key, xb), (n, k) in acc.items()]
    t = pd.DataFrame(rows, columns=["kind", "level", "key", "x_bin", "n", "k"])
    fits, glob = {}, {}
    for kind, tk in t.groupby("kind"):
        g, f = fit_kind(tk, XC)
        glob[kind] = g
        fits.update({(kind, lv, key): v for (lv, key), v in f.items()})
    default = {
        kd: (
            np.median([v["E"] for (k2, _, _), v in fits.items() if k2 == kd]),
            np.median([v["s"] for (k2, _, _), v in fits.items() if k2 == kd]),
        )
        for kd in glob
    }

    def rate(kind, ks, x):
        e, s = default[kind]
        for lv, key in reversed(list(zip(LEVELS, ks, strict=True))):
            if (kind, lv, key) in fits:
                e, s = fits[(kind, lv, key)]["E"], fits[(kind, lv, key)]["s"]
                break
        return float(p_obs(x, e, s, glob[kind]["c"], glob[kind]["log_a"]))

    ho = ev[ev.mol.map(split).eq("holdout") & ev.mol.isin(graphs_ok)]
    nll = {0: [0.0, 0], 1: [0.0, 0]}
    for m, kind, b1, b2, xb, n, k in ho.itertuples(index=False):
        ks, x = keys(m), XC[xb]
        p = (
            rate(kind, ks[b1], x)
            if b2 < 0
            else math.sqrt(rate(kind, ks[b1], x) * rate(kind, ks[b2], x))
        )
        p = min(max(p, 1e-6), 1 - 1e-6)
        nll[kind][0] -= k * math.log(p) + (n - k) * math.log(1 - p)
        nll[kind][1] += n
    out = {
        "nll": (nll[0][0] + nll[1][0]) / max(nll[0][1] + nll[1][1], 1),
        "nll_bridge": nll[0][0] / max(nll[0][1], 1),
        "nll_ring": nll[1][0] / max(nll[1][1], 1),
        "seconds": time.time() - t0,
    }
    print(f"table baseline (train-fitted): {out}", flush=True)
    return out


def batch_events(ev, span, mol_ids, device):
    parts = [ev.iloc[span[m][0] : span[m][1]].assign(bi=i) for i, m in enumerate(mol_ids)]
    e = pd.concat(parts)
    t = lambda c, dt=torch.long: torch.as_tensor(e[c].to_numpy().copy(), dtype=dt, device=device)  # noqa: E731
    return {
        "bi": t("bi"),
        "kind": t("kind"),
        "b1": t("b1"),
        "b2": t("b2"),
        "x": torch.as_tensor(XC[e.x_bin.to_numpy()], dtype=torch.float32, device=device),
        "n": t("n", torch.float32),
        "k": t("k", torch.float32),
    }


def nll_terms(model, mb, eb):
    e, s = model(mb)
    kind = eb["kind"]
    q1 = model.q(e[eb["bi"], eb["b1"]], s[eb["bi"], eb["b1"]], eb["x"], kind)
    b2 = eb["b2"].clamp(min=0)
    q2 = model.q(e[eb["bi"], b2], s[eb["bi"], b2], eb["x"], kind)
    q = torch.where(eb["b2"] >= 0, q1 * q2, q1)
    c = torch.sigmoid(model.logit_c[kind])
    p = (c + (1 - c) * q).clamp(1e-6, 1 - 1e-6)
    nll = -(eb["k"] * p.log() + (eb["n"] - eb["k"]) * (1 - p).log())
    return nll, eb["n"], kind


def evaluate(model, graphs, ev, span, ids, device, batch=256) -> dict:
    model.eval()
    tot = {0: [0.0, 0.0], 1: [0.0, 0.0]}
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            b = ids[i : i + batch]
            mb = {k: v.to(device) for k, v in collate([graphs[m] for m in b]).items()}
            nll, n, kind = nll_terms(model, mb, batch_events(ev, span, b, device))
            for kd in (0, 1):
                sel = kind == kd
                tot[kd][0] += float(nll[sel].sum())
                tot[kd][1] += float(n[sel].sum())
    model.train()
    return {
        "nll": (tot[0][0] + tot[1][0]) / max(tot[0][1] + tot[1][1], 1),
        "nll_bridge": tot[0][0] / max(tot[0][1], 1),
        "nll_ring": tot[1][0] / max(tot[1][1], 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", default="/tmp/bond_events")
    ap.add_argument("--spectra", type=int, default=200000)
    ap.add_argument("--build-workers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=120)
    args = ap.parse_args()
    t0 = time.time()
    if not (Path(args.events) / "events.parquet").exists():
        build(args.spectra, args.build_workers, args.events)
    mols, ev, span = load(args.events)
    graphs = {}
    for m, s in zip(mols.mol, mols.smiles, strict=True):
        if m in span:
            g = bond_graph(s)
            if g is not None:
                graphs[m] = g
    split = dict(zip(mols.mol, mols.split, strict=True))
    train = np.array([m for m in graphs if split[m] == "train"])
    hold = [m for m in graphs if split[m] == "holdout"]
    print(
        f"{len(train)} train / {len(hold)} holdout molecules, {len(ev)} event rows, "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    base = table_baseline(mols, ev, set(graphs))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = BondGNNConfig(d=args.d, layers=args.layers)
    model = BondGNN(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(train) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    best, step, log = None, 0, open(out / "log.jsonl", "w")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {cfg} ({n_params} params) on {device}", flush=True)
    for ep in range(args.epochs):
        rng.shuffle(train)
        run, nobs = 0.0, 0.0
        for i in range(0, len(train), args.batch):
            b = train[i : i + args.batch]
            mb = {k: v.to(device) for k, v in collate([graphs[m] for m in b]).items()}
            nll, n, _ = nll_terms(model, mb, batch_events(ev, span, b, device))
            loss = nll.sum() / n.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += float(nll.detach().sum())
            nobs += float(n.sum())
        h = evaluate(model, graphs, ev, span, hold, device)
        rec = {
            "epoch": ep + 1,
            "step": step,
            "train_nll": run / nobs,
            **{f"holdout_{k}": v for k, v in h.items()},
            "table_nll": base["nll"],
            "minutes": (time.time() - t0) / 60,
        }
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if best is None or h["nll"] < best["holdout_nll"]:
            best = rec
            torch.save(model.state_dict(), out / "model.pt")
            meta = {
                "model": cfg.to_dict(),
                "n_params": n_params,
                "best": best,
                "table": base,
                "log_a": model.log_a.tolist(),
                "c": torch.sigmoid(model.logit_c).tolist(),
            }
            (out / "config.json").write_text(json.dumps(meta, indent=1))
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit", flush=True)
            break
    print(f"best: {best}", flush=True)


if __name__ == "__main__":
    main()

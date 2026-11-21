"""Predict the per-fragment bond-weight correction from the piece's structure (user,
2026-11-21: helps pieces without spectral evidence, e.g. a class-2 molecule's own pieces).

Data: identity keys of the fragment table with n_spec >= 3, a hash sample (--share). Per key:
observed appearances O ("any": clean + shared-only - chance) and expected E under the global
bond model (curves of artifacts/models/fragcorr_v1/params.json, as casmi.fragcorr). Model:
PieceGNN (casmi.models.peakprofile) with one output g = log correction; context = polarity,
depth, size (energy aggregated). Loss: Poisson, O ~ Poisson(E exp(g)):
    loss = E exp(g) - O g      (weights every piece by its evidence)
Held out: 10 % of keys by hash (new pieces). Reported: held-out Poisson deviance vs g = 0
(correction 1, today's scorer) and the best constant; rank correlation of exp(g) with O / E on
held-out keys with E >= 5.

  python scripts/train_fragcorr_gnn.py --out artifacts/models/fragcorr_gnn1/model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch

from casmi.models.ckpt import save_epoch

sys.path.insert(0, str(Path(__file__).parent))
from build_fragment_correction import expected  # noqa: E402

from casmi.models.peakprofile import GraphStore, PieceGNN, context  # noqa: E402


def deviance(o, mu):
    o, mu = np.asarray(o, float), np.maximum(np.asarray(mu, float), 1e-12)
    t = np.where(o > 0, o * np.log(np.maximum(o, 1e-12) / mu), 0.0)
    return float(2 * (t - (o - mu)).sum() / len(o))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="artifacts/fragtable/fragments")
    ap.add_argument("--corr", default="artifacts/models/fragcorr_v1")
    ap.add_argument("--share", type=int, default=4, help="sample keys with key %% 16 < share")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--beta",
        default="1",
        help="exponent on the bond-weight share: 1 = correction, 0 = whole weight, learn",
    )
    ap.add_argument("--out", default="artifacts/models/fragcorr_gnn1/model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    d = con.execute(
        f"""SELECT key, pol, depth, n_heavy, ident, n_spec, n_clean, n_shared, n_ctl, w_share
            FROM read_parquet('{a.table}/part_*.parquet')
            WHERE kind = 'ident' AND n_spec >= 3 AND key % 16 < {a.share}"""
    ).df()
    curves = json.loads((Path(a.corr) / "params.json").read_text())["curves"]["any"]
    d["E"] = expected(d, curves)
    d["O"] = np.maximum(d.n_clean + d.n_shared - d.n_ctl, 0.0)
    d = d[d.E > 0].reset_index(drop=True)
    print(f"{len(d)} piece keys ({time.time() - t0:.0f} s)", flush=True)
    gs = GraphStore(d.ident.tolist())
    print(f"graphs built ({time.time() - t0:.0f} s)", flush=True)
    ctx = torch.from_numpy(
        context(d.depth.to_numpy(), d.pol.to_numpy(), np.zeros(len(d), int), d.n_heavy.to_numpy())
    )
    Ot = torch.tensor(d.O.to_numpy(), dtype=torch.float32)
    Et = torch.tensor(d.E.to_numpy(), dtype=torch.float32)
    # exposure model: mu = n_spec exp(g + beta (log E - log n_spec)); beta 1 -> mu = E exp(g)
    Nt = torch.tensor(d.n_spec.to_numpy(), dtype=torch.float32)
    lrel = torch.log(Et / Nt)  # log expected appearance rate under the bond model
    learn = a.beta == "learn"
    beta = torch.nn.Parameter(torch.tensor(1.0 if learn else float(a.beta)), requires_grad=learn)
    va = np.flatnonzero((d.key.to_numpy() // 16) % 10 == 0)
    tr = np.setdiff1d(np.arange(len(d)), va)
    net = PieceGNN(out_dim=1)
    b0 = float(a.beta) if not learn else 1.0
    base_mu = (Nt * torch.exp(b0 * lrel)).numpy()
    with torch.no_grad():  # start at the best constant for this exposure
        net.head[-1].bias.fill_(float(np.log(d.O.iloc[tr].sum() / base_mu[tr].sum())))
    opt = torch.optim.AdamW([*net.parameters(), beta], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    def mu_of(g, rows):
        eta = np.clip(g + float(beta) * lrel.numpy()[rows], -12, 4)
        return d.n_spec.to_numpy()[rows] * np.exp(eta)

    def predict(rows, bs=8192):
        net.eval()
        out = []
        with torch.no_grad():
            for b in range(0, len(rows), bs):
                r = rows[b : b + bs]
                out.append(net(gs.batch(r), ctx[r], torch.arange(len(r)))[:, 0])
        return torch.cat(out).numpy()

    best, best_state, best_ep, stale = np.inf, None, 0, 0
    for ep in range(a.epochs):
        net.train()
        perm = np.random.default_rng(ep).permutation(tr)
        tot, te0 = 0.0, time.time()
        for b in range(0, len(perm), a.batch):
            r = perm[b : b + a.batch]
            g = net(gs.batch(r), ctx[r], torch.arange(len(r)))[:, 0]
            eta = (g + beta * lrel[r]).clamp(-12, 4)  # log rate per spectrum
            loss = (Nt[r] * torch.exp(eta) - Ot[r] * eta).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(r)
        sched.step()
        mu_va = mu_of(predict(va), va)
        dev = deviance(d.O.to_numpy()[va], mu_va)
        mark = ""
        if dev < best - 1e-4:
            best, best_ep, stale = dev, ep + 1, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
            mark = " *"
        else:
            stale += 1
        print(
            f"  epoch {ep + 1}: train loss {tot / len(tr):.4f}  held-out deviance {dev:.4f}{mark}"
            f"  beta {float(beta):.3f}  ({time.time() - te0:.0f} s)",
            flush=True,
        )
        save_epoch(a.out, net, opt, ep + 1, {"dev": dev}, best=mark != "")
        if stale >= a.patience:
            print("  early stop")
            break
    net.load_state_dict(best_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": best_state,
            "arch": "gnn",
            "out_dim": 1,
            "epoch": best_ep,
            "beta": float(beta),
            "mode": a.beta,
        },
        a.out,
    )
    mu = mu_of(predict(va), va)
    o, e, n = d.O.to_numpy()[va], d.E.to_numpy()[va], d.n_spec.to_numpy()[va]
    print(f"\nheld-out keys {len(va)}, best epoch {best_ep}, beta {float(beta):.3f}")
    print(
        f"  Poisson deviance: bond model (correction 1) {deviance(o, e):.4f}; "
        f"one global rate {deviance(o, n * o.sum() / n.sum()):.4f}; GNN {deviance(o, mu):.4f}"
    )
    big = e >= 5
    rate = pd.Series(o[big] / n[big]).rank()
    r = rate.corr(pd.Series(mu[big] / n[big]).rank())
    rb = rate.corr(pd.Series(e[big] / n[big]).rank())
    print(
        f"  rank correlation with the observed appearance rate ({big.sum()} keys, E >= 5): "
        f"bond model {rb:.3f}, GNN {r:.3f}"
    )
    for lo, hi in ((0, 1), (1, 5), (5, 1e9)):
        m = (e >= lo) & (e < hi)
        print(
            f"  E in [{lo}, {hi}): {m.sum()} keys, deviance bond model -> GNN: "
            f"{deviance(o[m], e[m]):.4f} -> {deviance(o[m], mu[m]):.4f}"
        )


if __name__ == "__main__":
    main()

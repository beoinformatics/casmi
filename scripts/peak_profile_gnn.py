"""Peak-isomer sub-challenge: graph-network profile model (casmi.models.peakprofile.PieceGNN),
compared with the fingerprint MLP (v3) on the same split and the same examples.

Same data and split as scripts/peak_profile_model.py (test: ik14 hash < 0.2, held-out
calibration 0.2-0.3, train the rest). Early stopping on the held-out cross-entropy. Reports
test cross-entropy (all / piece seen in training / unseen) and the open-set sub-challenge
(model only: rank all same-formula pieces of the data by sum_k q_k log p_k).

  python scripts/peak_profile_gnn.py --out artifacts/models/peakprofile_gnn1/model.pt
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.models.ckpt import save_epoch

sys.path.insert(0, str(Path(__file__).parent))
from peak_isomer_bench import KN, egroup, is_test, rank_of  # noqa: E402

from casmi.models.peakprofile import (  # noqa: E402
    NBITS,
    Net,
    PieceGNN,
    collate_graphs,
    context,
    piece_fps,
    piece_graph,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", default="artifacts/peakiso/clusters")
    ap.add_argument("--v3", default="artifacts/models/peakprofile_v3/model.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="artifacts/models/peakprofile_gnn1/model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    cols = ["ik14", "pol", "ebin", "depth", "n_heavy", "ident", "formula"]
    d = pd.concat(
        pd.read_parquet(f, columns=cols + [f"v_{k}" for k in KN])
        for f in sorted(glob.glob(f"{a.clusters}/part_*.parquet"))
    )
    v = d[[f"v_{k}" for k in KN]].to_numpy(np.float32)
    keep = v.sum(1) > 0
    d, v = d[keep].reset_index(drop=True), v[keep]
    q = v / v.sum(1, keepdims=True)
    test = np.array([is_test(x, 0.2) for x in d.ik14])
    cal = np.array([is_test(x, 0.3) for x in d.ik14]) & ~test
    tr = np.flatnonzero(~test & ~cal)
    uid, inv = np.unique(d.ident.to_numpy(), return_inverse=True)
    depth = d.groupby("ident").depth.min().reindex(uid).to_numpy()
    heavy = d.groupby("ident").n_heavy.first().reindex(uid).to_numpy()
    graphs = [piece_graph(s) for s in uid]
    eg = egroup(d.ebin)
    pol = d.pol.to_numpy()
    print(f"{len(d)} clusters, {len(uid)} pieces, graphs built in {time.time() - t0:.0f} s")

    def ctx_of(rows):
        return torch.from_numpy(context(depth[inv[rows]], pol[rows], eg[rows], heavy[inv[rows]]))

    def gnn_logp(net, rows, bs=4096):
        out = []
        net.eval()
        with torch.no_grad():
            for b in range(0, len(rows), bs):
                r = rows[b : b + bs]
                u, gsel = np.unique(inv[r], return_inverse=True)
                g = collate_graphs([graphs[i] for i in u])
                out.append(torch.log_softmax(net(g, ctx_of(r), torch.from_numpy(gsel)), -1))
        return torch.cat(out).numpy()

    net = PieceGNN(a.d, a.layers)
    print(f"PieceGNN: {sum(p.numel() for p in net.parameters())} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    va = np.flatnonzero(cal)
    Q = torch.from_numpy(q)
    best, best_state, best_ep, stale = np.inf, None, 0, 0
    for ep in range(a.epochs):
        net.train()
        perm = np.random.default_rng(ep).permutation(tr)
        tot, te0 = 0.0, time.time()
        for b in range(0, len(perm), a.batch):
            r = perm[b : b + a.batch]
            u, gsel = np.unique(inv[r], return_inverse=True)
            g = collate_graphs([graphs[i] for i in u])
            lp = torch.log_softmax(net(g, ctx_of(r), torch.from_numpy(gsel)), -1)
            loss = -(Q[r] * lp).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(r)
        sched.step()
        ce_va = float(-(q[va] * gnn_logp(net, va)).sum(1).mean())
        mark = ""
        if ce_va < best - 1e-4:
            best, best_ep, stale = ce_va, ep + 1, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
            mark = " *"
        else:
            stale += 1
        print(
            f"  epoch {ep + 1}: train CE {tot / len(tr):.4f}  held-out CE {ce_va:.4f}{mark}"
            f"  ({time.time() - te0:.0f} s)",
            flush=True,
        )
        save_epoch(a.out, net, opt, ep + 1, {"ce_va": ce_va}, best=mark != "")
        if stale >= a.patience:
            print(f"  early stop: no held-out improvement for {a.patience} epochs")
            break
    net.load_state_dict(best_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": best_state, "arch": "gnn", "d": a.d, "layers": a.layers, "epoch": best_ep},
        a.out,
    )
    print(f"best epoch {best_ep}: held-out CE {best:.4f} -> {a.out}")

    # test: GNN vs v3 on the same examples
    te = np.flatnonzero(test)
    lp_g = gnn_logp(net, te)
    ck = torch.load(a.v3, map_location="cpu", weights_only=False)
    mlp = Net(NBITS + 7, ck.get("hidden", 256))
    mlp.load_state_dict(ck["state"])
    mlp.eval()
    fp = piece_fps(list(uid))

    def mlp_logp(rows):
        x = np.concatenate([fp[inv[rows]], ctx_of(rows).numpy()], 1)
        with torch.no_grad():
            return torch.log_softmax(mlp(torch.from_numpy(x)), -1).numpy()

    lp_m = mlp_logp(te)
    seen_keys = set(zip(pol[tr], inv[tr], strict=True))
    seen = np.array([(p, i) in seen_keys for p, i in zip(pol[te], inv[te], strict=True)])
    ce_g, ce_m = -(q[te] * lp_g).sum(1), -(q[te] * lp_m).sum(1)
    qbar = q[tr].mean(0)
    ce_c = -(q[te] * np.log(qbar)).sum(1)
    print("\ntest cross-entropy")
    print(
        pd.DataFrame(
            {
                "constant": [ce_c.mean(), ce_c[seen].mean(), ce_c[~seen].mean()],
                "v3 (fingerprint MLP)": [ce_m.mean(), ce_m[seen].mean(), ce_m[~seen].mean()],
                "GNN": [ce_g.mean(), ce_g[seen].mean(), ce_g[~seen].mean()],
                "share": [1.0, seen.mean(), 1 - seen.mean()],
            },
            index=["all", "piece seen in training", "unseen"],
        )
        .round(3)
        .to_string()
    )

    # open-set sub-challenge, model only
    gkey = (d.pol + "|" + d.formula).to_numpy()
    pools = pd.Series(inv).groupby(gkey).unique()
    rows = []
    rng = np.random.default_rng(0)
    sample = rng.permutation(te)[:20000]
    for j in sample:
        pool = pools[gkey[j]]
        if len(pool) < 2:
            continue
        t = int(np.flatnonzero(pool == inv[j])[0])
        rr = np.repeat(j, len(pool))
        c = torch.from_numpy(context(depth[pool], pol[rr], eg[rr], heavy[pool]))
        g = collate_graphs([graphs[i] for i in pool])
        with torch.no_grad():
            lg = torch.log_softmax(net(g, c, torch.arange(len(pool))), -1).numpy()
            x = np.concatenate([fp[pool], c.numpy()], 1)
            lm = torch.log_softmax(mlp(torch.from_numpy(x)), -1).numpy()
        sg, sm = (lg * q[j]).sum(1), (lm * q[j]).sum(1)
        rows.append(
            {
                "seen": (pol[j], inv[j]) in seen_keys,
                "n": len(pool),
                "chance": np.mean(1.0 / np.arange(1, len(pool) + 1)),
                "v3": 1 / rank_of(sm, t),
                "GNN": 1 / rank_of(sg, t),
                "top1_v3": float(np.argmax(sm) == t),
                "top1_GNN": float(np.argmax(sg) == t),
            }
        )
    r = pd.DataFrame(rows)
    print(
        f"\nopen-set sub-challenge, model only ({len(r)} test peaks, "
        f"median {r.n.median():.0f} candidates)"
    )
    m = ["chance", "v3", "GNN", "top1_v3", "top1_GNN"]
    print(r[m].mean().round(3).to_string())
    print(r.groupby("seen")[m].mean().round(3).assign(n=r.groupby("seen").size()).to_string())
    dd = (r.GNN - r.v3).to_numpy()
    lo, hi = np.percentile(dd[rng.integers(0, len(dd), (2000, len(dd)))].mean(1), [2.5, 97.5])
    print(f"GNN - v3: {dd.mean():+.3f} ({lo:+.3f} .. {hi:+.3f})")


if __name__ == "__main__":
    main()

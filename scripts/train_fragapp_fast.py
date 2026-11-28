"""Batched training of the parent-aware fragment appearance model (casmi.models.fragapp).

Same data, split, loss and report as scripts/train_fragapp.py (which stays as the simple
per-molecule version), but:
  - one-time cache (artifacts/fragevents/cache/): fragment atom lists as 128-bit masks, molecule
    graphs, per-row context; later runs load it in seconds
  - many molecules per step: one message-passing pass over their concatenated graphs, then a
    dense padded readout for all their fragments at once (readout_groups_dense /
    readout_slot_dense)

  python scripts/train_fragapp_fast.py --readout groups \
      --out artifacts/models/fragapp_groups/model.pt
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from casmi.models.ckpt import save_epoch

sys.path.insert(0, str(Path(__file__).parent))
from train_fragapp import held_out, spectrum_auc, wbce  # noqa: E402

from casmi.models.fragapp import N_CTX as N_CONTEXT_FA  # noqa: E402
from casmi.models.fragapp import (  # noqa: E402
    FragAppearance,
    SlotAppearance,
    context,
    mol_graph,
    pad_states,
    readout_groups_dense,
    readout_slot_dense,
)

MAX_ATOMS = 128


def build_cache(events: Path, neg_keep: float = 1.0, seed: int = 0) -> None:
    """Stream the event files one at a time into compact numeric arrays (text columns are never
    held for all rows at once: the merged sets reach tens of millions of rows); duplicates of
    (spectrum, fragment) across merged sets are dropped at the end."""
    cache = events / "cache"
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    files = sorted(glob.glob(f"{events}/events/*part_*.parquet"))
    names = pq.ParquetFile(files[0]).schema_arrow.names
    kcols = [c for c in names if c.startswith("comb_")]
    cols = ["ik14", "row", "pol", "x", "depth", "atoms", "w_share", "y", "weight"]
    cols += ["share"] if "share" in names else []
    cols += kcols
    smi = pd.read_parquet(events / "molecules.parquet").set_index("ik14").smiles
    iks = sorted(
        set().union(*(set(pq.read_table(f, columns=["ik14"]).column(0).to_pylist()) for f in files))
    )
    graphs, keep = {}, []
    for ik in iks:
        g = mol_graph(smi[ik])
        if g is not None and g[0].shape[0] <= MAX_ATOMS:
            graphs[ik] = g
            keep.append(ik)
    mol_id = {ik: i for i, ik in enumerate(keep)}
    n_atoms = np.array([graphs[ik][0].shape[0] for ik in keep], np.int32)
    # pass 1 (y and ik14 only): which rows to keep, so arrays are allocated for the kept rows
    # only (full multi-energy set: ~260M rows before thinning, ~80M after; 2026-11-22)
    rng = np.random.default_rng(seed)
    sels = []
    for f in files:
        t = pq.read_table(f, columns=["ik14", "y"]).to_pandas()
        sel = t.ik14.isin(mol_id).to_numpy()
        if neg_keep < 1:
            sel = sel & ((t.y.to_numpy() != 0) | (rng.random(len(t)) < neg_keep))
        sels.append(sel)
    total = int(sum(int(x.sum()) for x in sels))
    print(f"cache: {total} rows kept of {sum(len(x) for x in sels)}", flush=True)
    out = {
        "mol": np.zeros(total, np.int32),
        "bits": np.zeros((total, 2), np.uint64),
        "ctx": np.zeros((total, N_CONTEXT_FA), np.float32),
        "y": np.zeros(total, np.float32),
        "weight": np.zeros(total, np.float32),
        "w_share": np.zeros(total, np.float32),
        "depth": np.zeros(total, np.int8),
        "pos": np.zeros(total, bool),
        "row": np.zeros(total, np.int64),
        "size": np.zeros(total, np.int32),
        "x": np.zeros(total, np.float32),
        "share": np.zeros(total, np.float32),
        "comb": np.full((total, 7), np.nan, np.float32),
        "cat": np.full(total, np.nan, np.float32),  # share kept by the cation (adduct sets)
    }
    n = 0
    for f, sel in zip(files, sels, strict=True):
        have = pq.ParquetFile(f).schema_arrow.names  # merged sets: old files lack "cat"
        d = pq.read_table(f, columns=cols + (["cat"] if "cat" in have else [])).to_pandas()
        d = d[sel].copy()
        if neg_keep < 1:
            d.loc[d.y == 0, "weight"] = d.loc[d.y == 0, "weight"] / neg_keep
        k = len(d)
        sl = slice(n, n + k)
        m = d.ik14.map(mol_id).to_numpy(np.int32)
        for i, s_ in enumerate(d.atoms.to_numpy()):
            for at in map(int, s_.split(",")):
                out["bits"][n + i, at >> 6] |= np.uint64(1) << np.uint64(at & 63)
                out["size"][n + i] += 1
        pos = d.pol.to_numpy() == "+"
        out["mol"][sl] = m
        out["ctx"][sl] = context(
            d.depth.to_numpy(), pos, d.x.to_numpy(), out["size"][sl] / n_atoms[m]
        )
        out["y"][sl] = d.y.to_numpy(np.float32)
        out["weight"][sl] = d.weight.to_numpy(np.float32)
        out["w_share"][sl] = d.w_share.to_numpy(np.float32)
        out["depth"][sl] = d.depth.to_numpy(np.int8)
        out["pos"][sl] = pos
        out["row"][sl] = d.row.to_numpy(np.int64)
        out["x"][sl] = d.x.to_numpy(np.float32)
        if "share" in d:
            out["share"][sl] = d["share"].to_numpy(np.float32)
        if kcols:
            out["comb"][sl] = d[kcols].to_numpy(np.float32)
        if "cat" in d:
            out["cat"][sl] = d["cat"].to_numpy(np.float32)
        n += k
        del d
    out = {k_: v[:n] for k_, v in out.items()}
    # molecule in the key: decoy sets score several isomers on one spectrum row (same atom
    # indices, different molecules); for ordinary sets a row has one molecule, so no change
    key = np.stack(
        [out["mol"].astype(np.uint64), out["row"].astype(np.uint64), out["bits"][:, 0], out["bits"][:, 1]], 1
    )
    _, first = np.unique(key, axis=0, return_index=True)
    first.sort()
    for k_ in list(out):  # one array at a time
        out[k_] = out[k_][first]
    np.savez_compressed(cache / "rows.npz", **out)  # ~10x smaller; read whole, never mmapped
    save_graphs(cache / "graphs.npz", [graphs[ik] for ik in keep], keep)
    print(
        f"cache built: {len(first)} rows ({len(key) - len(first)} duplicates dropped), "
        f"{len(keep)} molecules, {time.time() - t0:.0f} s",
        flush=True,
    )


def save_graphs(path: Path, graphs: list, iks) -> None:
    """Molecule graphs as concatenated arrays + offsets (one read each, not 4 per molecule).

    Adjacency is not stored: it is rebuilt from the (both-direction) edge list on load.
    """
    n_atoms = np.array([g[0].shape[0] for g in graphs], np.int32)
    n_edges = np.array([g[1].shape[0] for g in graphs], np.int64)
    np.savez_compressed(
        path,
        format=np.int32(2),
        n_atoms=n_atoms,
        iks=np.array(iks),
        atoms=np.concatenate([g[0] for g in graphs]),
        edges=np.concatenate([g[1] for g in graphs]),  # local atom indices
        bonds=np.concatenate([g[2] for g in graphs]),
        edge_off=np.concatenate([[0], np.cumsum(n_edges)]),
    )


def load_graphs(path: Path, dev=None):
    """-> (G, n_atoms, iks); G[i] = (atoms, edges, bonds, float adjacency) tensors on ``dev``.

    Each G[i] is a view into a few big device tensors (one host-to-device copy per array).
    Old caches (four zip members per molecule) are still read, slowly.
    """
    dev = torch.device(dev or "cpu")
    gz = np.load(path)
    n_atoms, iks = gz["n_atoms"], gz["iks"]
    if "format" not in gz.files:  # legacy layout: convert once, then load the new one
        # read members straight from the zip: NpzFile[key] scans a list of all member names
        # in numpy < 2.3 (quadratic: ~1 h for 174k molecules on the pod)
        def rd(name):
            with gz.zip.open(name + ".npy") as f:
                return np.lib.format.read_array(f)

        graphs = [(rd(f"a{i}"), rd(f"e{i}"), rd(f"b{i}")) for i in range(len(iks))]
        gz.close()
        tmp = path.with_name(path.stem + ".v2.npz")
        save_graphs(tmp, graphs, iks)
        tmp.replace(path)
        print(f"graph cache converted to the concatenated layout: {path}", flush=True)
        return load_graphs(path, dev)
    na = n_atoms.astype(np.int64)
    a_off = np.concatenate([[0], np.cumsum(na)])
    e_off = gz["edge_off"]
    sq_off = np.concatenate([[0], np.cumsum(na * na)])
    edges = gz["edges"]
    mol_of_edge = np.repeat(np.arange(len(na)), np.diff(e_off))
    flat_ix = sq_off[mol_of_edge] + edges[:, 0] * na[mol_of_edge] + edges[:, 1]
    adj = torch.zeros(int(sq_off[-1]), dtype=torch.float32, device=dev)
    adj[torch.from_numpy(flat_ix).to(dev)] = 1.0
    A = torch.from_numpy(gz["atoms"]).to(dev)
    E = torch.from_numpy(edges).to(dev)
    B = torch.from_numpy(gz["bonds"]).to(dev)
    G = [
        (
            A[a_off[i] : a_off[i + 1]],
            E[e_off[i] : e_off[i + 1]],
            B[e_off[i] : e_off[i + 1]],
            adj[sq_off[i] : sq_off[i + 1]].view(int(na[i]), int(na[i])),
        )
        for i in range(len(na))
    ]
    return G, n_atoms, iks


def unpack(bits: np.ndarray, n: int) -> np.ndarray:
    """(r, 2) uint64 -> (r, n) float32 membership."""
    b = np.unpackbits(bits.view(np.uint8).reshape(len(bits), 16), axis=1, bitorder="little")
    return b[:, :n].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents")
    ap.add_argument("--piece", default="artifacts/models/fragcorr_gnn_b0/model.pt")
    ap.add_argument("--readout", default="groups", choices=["groups", "slot"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--mols", type=int, default=0, help="molecules per step (0: 64 / 16)")
    ap.add_argument("--rows", type=int, default=0, help="rows per molecule (0: 256 / 128)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--share", type=float, default=1.0, help="use this share of the molecules")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="artifacts/models/fragapp_groups/model.pt")
    a = ap.parse_args()
    slot = a.readout == "slot"
    M = a.mols or (16 if slot else 64)
    R = a.rows or (128 if slot else 256)
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    ev = Path(a.events)
    if not (ev / "cache" / "rows.npz").exists():
        build_cache(ev)
    t0 = time.time()
    rz = dict(np.load(ev / "cache" / "rows.npz"))
    G, n_atoms, iks = load_graphs(ev / "cache" / "graphs.npz")
    mol = rz["mol"]
    order = np.argsort(mol, kind="stable")
    bounds = np.searchsorted(mol[order], np.arange(len(iks) + 1))
    rows_of = [order[bounds[i] : bounds[i + 1]] for i in range(len(iks))]
    test = np.array([held_out(str(ik)) for ik in iks])
    use = np.random.default_rng(1).random(len(iks)) < a.share  # same subsample for both splits
    tr_m, te_m = np.flatnonzero(~test & use), np.flatnonzero(test & use)
    Y, W, CTX = rz["y"], rz["weight"], torch.from_numpy(rz["ctx"])
    print(
        f"{len(mol)} rows, {len(iks)} molecules; using {len(tr_m)} train / {len(te_m)} held out; "
        f"loaded in "
        f"{time.time() - t0:.0f} s; readout {a.readout}, {M} molecules x {R} rows per step",
        flush=True,
    )
    net = SlotAppearance() if slot else FragAppearance()
    rate = float((Y * W).sum() / W.sum())
    with torch.no_grad():
        net.head[-1].bias.fill_(float(np.log(rate / (1 - rate))))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    readout = readout_slot_dense if slot else readout_groups_dense

    def forward(items):
        """items: list of (molecule, row indices) -> (logits (k, R'), row index (k, R'), mask)."""
        ms = [m for m, _ in items]
        at = torch.cat([G[m][0] for m in ms])
        offs = np.concatenate([[0], np.cumsum([int(n_atoms[m]) for m in ms])])
        ed = torch.cat([G[m][1] + int(offs[i]) for i, m in enumerate(ms)])
        bo = torch.cat([G[m][2] for m in ms])
        h = net.atom_states(at, ed, bo)
        hp, valid = pad_states(h, [int(n_atoms[m]) for m in ms])
        n = hp.shape[1]
        r = max(len(ix) for _, ix in items)
        adj = torch.zeros(len(ms), n, n)
        frag = torch.zeros(len(ms), r, n)
        ctx = torch.zeros(len(ms), r, CTX.shape[1])
        idx = np.zeros((len(ms), r), np.int64)
        rmask = np.zeros((len(ms), r), bool)
        for i, (m, ix) in enumerate(items):
            k = int(n_atoms[m])
            adj[i, :k, :k] = G[m][3]
            frag[i, : len(ix), :k] = torch.from_numpy(unpack(rz["bits"][ix], k))
            ctx[i, : len(ix)] = CTX[ix]
            idx[i, : len(ix)] = ix
            rmask[i, : len(ix)] = True
        return readout(net, hp, valid, adj, frag, ctx), idx, rmask

    def predict(mols, chunk=512, per_step=8):
        net.eval()
        out = np.zeros(len(mol))
        items = [
            (m, rows_of[m][b : b + chunk]) for m in mols for b in range(0, len(rows_of[m]), chunk)
        ]
        with torch.no_grad():
            for b in range(0, len(items), per_step):
                lg, idx, rm = forward(items[b : b + per_step])
                out[idx[rm]] = torch.sigmoid(lg).numpy()[rm]
        return out

    te_idx = np.concatenate([rows_of[m] for m in te_m])
    rng = np.random.default_rng(0)
    best, best_state, best_ep, stale = np.inf, None, 0, 0
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(tr_m)
        tot, tw, te0 = 0.0, 0.0, time.time()
        for b in range(0, len(perm), M):
            items = []
            for m in perm[b : b + M]:
                ix = rows_of[m]
                if len(ix) > R:
                    ix = rng.choice(ix, R, replace=False)
                items.append((m, ix))
            lg, idx, rm = forward(items)
            y = torch.from_numpy(Y[idx]) * torch.from_numpy(rm)
            w = torch.from_numpy(W[idx]) * torch.from_numpy(rm)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, y, reduction="none")
            loss = (w * bce).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * float(w.sum())
            tw += float(w.sum())
        sched.step()
        p = predict(te_m)
        ce = wbce(Y[te_idx], p[te_idx], W[te_idx])
        auc = spectrum_auc(
            pd.DataFrame({"row": rz["row"][te_idx], "y": Y[te_idx], "weight": W[te_idx]}),
            p[te_idx],
        )
        mark = ""
        if ce < best - 1e-5:
            best, best_ep, stale = ce, ep + 1, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
            mark = " *"
        else:
            stale += 1
        print(
            f"  epoch {ep + 1}: train CE {tot / tw:.4f}  held-out CE {ce:.4f}{mark}  "
            f"AUC {auc:.3f}  "
            f"({time.time() - te0:.0f} s)",
            flush=True,
        )
        save_epoch(a.out, net, opt, ep + 1, {"ce": ce, "auc": auc}, best=mark != "")
        if stale >= a.patience:
            print("  early stop")
            break
    net.load_state_dict(best_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "epoch": best_ep, "readout": a.readout}, a.out)
    p = predict(te_m)
    report(a, rz, ev, te_idx, p[te_idx], rng)


def report(a, rz, ev, te_idx, p_model, rng) -> None:
    Y, W = rz["y"], rz["weight"]
    y, w = Y[te_idx], W[te_idx]
    te = pd.DataFrame({"row": rz["row"][te_idx], "y": y, "weight": w})
    tr = np.setdiff1d(np.arange(len(Y)), te_idx)
    sub = rng.choice(tr, min(len(tr), 500_000), replace=False)

    def feats(ix):
        return torch.tensor(
            np.stack(
                [
                    np.log(np.maximum(rz["w_share"][ix], 1e-12)),
                    rz["depth"][ix] >= 2,
                    rz["pos"][ix],
                    np.ones(len(ix)),
                ],
                1,
            ),
            dtype=torch.float32,
        )

    coef = torch.zeros(4, requires_grad=True)
    lb = torch.optim.LBFGS([coef], max_iter=200)
    Xs, ys, ws = feats(sub), torch.tensor(Y[sub]), torch.tensor(W[sub])

    def closure():
        lb.zero_grad()
        lo = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                Xs @ coef, ys, weight=ws, reduction="sum"
            )
            / ws.sum()
        )
        lo.backward()
        return lo

    lb.step(closure)
    p_bond = torch.sigmoid(feats(te_idx) @ coef.detach()).numpy()
    p_piece = None
    if Path(a.piece).exists() and (ev / "cache" / "ident.parquet").exists():
        from casmi.models.peakprofile import GraphStore, PieceGNN
        from casmi.models.peakprofile import context as pctx

        ck = torch.load(a.piece, map_location="cpu", weights_only=False)
        pn = PieceGNN(out_dim=1)
        pn.load_state_dict(ck["state"])
        pn.eval()
        ident = pd.read_parquet(ev / "cache" / "ident.parquet").ident.to_numpy()[te_idx]
        uid, inv = np.unique(ident, return_inverse=True)
        gs = GraphStore(list(uid))
        c = torch.from_numpy(
            pctx(
                rz["depth"][te_idx],
                np.where(rz["pos"][te_idx], "+", "-"),
                np.zeros(len(te_idx), int),
                rz["size"][te_idx],
            )
        )
        g = np.zeros(len(te_idx))
        with torch.no_grad():
            for b in range(0, len(te_idx), 8192):
                r = np.arange(b, min(b + 8192, len(te_idx)))
                u, gsel = np.unique(inv[r], return_inverse=True)
                g[r] = pn(gs.batch(u), c[r], torch.from_numpy(gsel))[:, 0].numpy()
        p_piece = np.clip(np.exp(g), 1e-6, 1 - 1e-6)
    print(f"\nheld-out rows {len(te_idx)}")
    print(f"{'predictor':42s} {'weighted CE':>12s} {'AUC within spectrum':>20s}")
    for name, pr in (
        ("constant rate", np.full(len(y), (y * w).sum() / w.sum())),
        ("bond model (logistic on weight share)", p_bond),
        ("piece-only network (AUC optimistic)", p_piece),
        (f"parent-aware network ({a.readout})", p_model),
    ):
        if pr is not None:
            print(f"{name:42s} {wbce(y, pr, w):12.4f} {spectrum_auc(te, pr):20.3f}")


if __name__ == "__main__":
    main()

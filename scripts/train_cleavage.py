"""Train the bond-cleavage forward model on single-cleavage events from the assignments.

    python scripts/train_cleavage.py --data artifacts/fragments_small --epochs 10 \
        --out artifacts/models/cleavage_small

Easy regime: [f+H]/[f-H] ions, unambiguous assignments, depth 0 (intact) and depth-1 events:
bridge cleavages (one bond) and ring openings (two bonds of one ring). Each spectrum
becomes a target distribution over events (intact, bond k broken with side s charged) with
probabilities = intensity shares. Loss: cross-entropy. Metrics on held-out structures: cosine
between predicted and observed event distributions (the single-cleavage spectrum), top-1 event
accuracy, and the share of observed intensity that lands on the model's top-5 events.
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

from casmi import chem  # noqa: E402
from casmi.models.cleavage import (  # noqa: E402
    N_BOND_FEAT,
    N_COND,
    CleavageConfig,
    CleavageModel,
    bond_table,
    event_index,
    mol_graph,
)


def load_events(data: Path, ce_of=None, max_spectra: int = 0, seed: int = 0):
    """Per spectrum: target distribution over events. Scalar columns are read first and the
    spectra are sampled *before* the (large) fragment atom lists are joined, so a 32M-row corpus
    does not have to fit in memory three times over."""
    import pyarrow.parquet as pq

    cols = [
        "ik14",
        "row",
        "frag_id",
        "depth",
        "n_alt",
        "ion",
        "h_shift",
        "intensity",
        "adduct",
        "precursor_mz",
    ]
    a = pq.read_table(data / "assignments", columns=cols).to_pandas()
    a = a[(a.depth <= 1) & (a.n_alt == 1) & (a.ion == 0) & (a.h_shift.abs() <= 2)]
    a = a.drop_duplicates(["row", "frag_id"])
    rows = a.row.unique()
    if max_spectra and len(rows) > max_spectra:
        rows = np.random.default_rng(seed).choice(rows, max_spectra, replace=False)
        a = a[a.row.isin(set(rows.tolist()))]
    a = a.reset_index(drop=True)
    need = a[["ik14", "frag_id"]].drop_duplicates()
    fr = pq.read_table(data / "fragments.parquet", columns=["ik14", "frag_id", "atoms"]).to_pandas()
    fr = fr.merge(need, on=["ik14", "frag_id"], how="inner")
    a = a.merge(fr, on=["ik14", "frag_id"], how="inner")
    st = pd.read_parquet(data / "structures.parquet").set_index("ik14").smiles
    print(f"{len(a)} assignments in {a.row.nunique()} spectra after filtering/sampling", flush=True)
    tables: dict[str, tuple] = {}
    spectra, n_skipped = [], 0
    ik_col, inten, atoms_col, depth_col = (
        a.ik14.to_numpy(),
        a.intensity.to_numpy(),
        a.atoms.to_numpy(),
        a.depth.to_numpy(),
    )
    add_col, prec_col = a.adduct.to_numpy(), a.precursor_mz.to_numpy()
    for row, idx in a.groupby("row", sort=False).indices.items():
        ik = ik_col[idx[0]]
        if ik not in st.index:
            continue
        smi = st[ik]
        if smi not in tables:
            g, bt = mol_graph(smi), bond_table(smi)
            tables[smi] = (g, bt, event_index(bt) if bt is not None else None)
        g, bt, eidx = tables[smi]
        if g is None or bt is None:
            continue
        events, weights = [], []
        for i in idx:
            if depth_col[i] == 0:
                events.append(0)
                weights.append(inten[i])
                continue
            key = frozenset(np.asarray(atoms_col[i], dtype=int).tolist())
            if key in eidx:
                events.append(eidx[key])
                weights.append(inten[i])
            else:
                n_skipped += 1
        if len(events) < 2:
            continue
        w = np.asarray(weights, np.float32)
        w /= w.sum()
        tgt = np.zeros(1 + 2 * len(bt.bonds) + 2 * len(bt.pairs), np.float32)
        np.add.at(tgt, np.asarray(events), w)
        pos = chem.parse_adduct(add_col[idx[0]]).charge > 0
        ce = float(ce_of[row]) if ce_of is not None else -1.0
        cond = np.array(
            [float(pos), ce / 100.0 if ce >= 0 else -1.0, np.log(float(prec_col[idx[0]]))],
            np.float32,
        )
        spectra.append({"ik14": ik, "smiles": smi, "target": tgt, "cond": cond})
    print(f"depth-1 fragments without an event (neither bridge cut nor ring pair): {n_skipped}")
    return spectra, tables


class Batcher:
    def __init__(self, spectra, tables, batch_size: int, seed: int = 0):
        self.spectra, self.tables, self.bs = spectra, tables, batch_size
        self.rng = np.random.default_rng(seed)

    def batches(self, shuffle: bool):
        order = self.rng.permutation(len(self.spectra)) if shuffle else np.arange(len(self.spectra))
        for s in range(0, len(order), self.bs):
            yield self.collate([self.spectra[i] for i in order[s : s + self.bs]])

    def collate(self, items):
        gs = [self.tables[it["smiles"]] for it in items]
        n_max = max(g[0].shape[0] for g, _, _ in gs)
        m_max = max(len(bt.bonds) for _, bt, _ in gs)
        p_max = max(1, max(len(bt.pairs) for _, bt, _ in gs))
        B = len(items)
        F = gs[0][0][0].shape[1]
        T = gs[0][0][1].shape[0]
        x = np.zeros((B, n_max, F), np.float32)
        adj = np.zeros((B, T, n_max, n_max), np.float32)
        nm = np.zeros((B, n_max), np.float32)
        bonds = np.zeros((B, m_max, 2), np.int64)
        bm = np.zeros((B, m_max), np.float32)
        bf = np.zeros((B, m_max, N_BOND_FEAT), np.float32)
        pairs = np.zeros((B, p_max, 2), np.int64)
        pm = np.zeros((B, p_max), np.float32)
        ps = np.zeros((B, p_max, n_max), np.float32)
        cond = np.zeros((B, N_COND), np.float32)
        tgt = np.zeros((B, 1 + 2 * m_max + 2 * p_max), np.float32)
        for b, (it, ((gx, gadj), bt, _)) in enumerate(zip(items, gs, strict=True)):
            n, m, p = gx.shape[0], len(bt.bonds), len(bt.pairs)
            x[b, :n], adj[b, :, :n, :n], nm[b, :n] = gx, gadj, 1
            bonds[b, :m], bm[b, :m], bf[b, :m] = bt.bonds, 1, bt.feats
            if p:
                pairs[b, :p], pm[b, :p] = bt.pairs, 1
                for q, s in enumerate(bt.pair_sides):
                    ps[b, q, s] = 1
            cond[b] = it["cond"]
            t = it["target"]
            tgt[b, 0] = t[0]
            tgt[b, 1 : 1 + 2 * m] = t[1 : 1 + 2 * m]
            tgt[b, 1 + 2 * m_max : 1 + 2 * m_max + 2 * p] = t[1 + 2 * m : 1 + 2 * m + 2 * p]
        t = torch.from_numpy
        return (
            t(x),
            t(adj),
            t(nm),
            t(bonds),
            t(bm),
            t(bf),
            t(cond),
            t(pairs),
            t(pm),
            t(ps),
            t(tgt),
        )


def evaluate(model, batcher, device) -> dict[str, float]:
    model.eval()
    cos, top1, top5, n = 0.0, 0, 0.0, 0
    with torch.no_grad():
        for *inp, tgt in batcher.batches(shuffle=False):
            logp = model(*(t.to(device) for t in inp)).cpu()
            p = logp.exp()
            p = torch.nan_to_num(p, nan=0.0)
            cos += float(
                ((p * tgt).sum(1) / (p.norm(dim=1) * tgt.norm(dim=1)).clamp(min=1e-9)).sum()
            )
            top1 += int((p.argmax(1) == tgt.argmax(1)).sum())
            k = min(5, p.shape[1])
            idx = p.topk(k, dim=1).indices
            top5 += float(torch.gather(tgt, 1, idx).sum())
            n += len(tgt)
    return {
        "cosine": cos / max(1, n),
        "top1_event": top1 / max(1, n),
        "top5_mass": top5 / max(1, n),
        "n": n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/fragments_small")
    ap.add_argument("--out", default="artifacts/models/cleavage_small")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--max-spectra", type=int, default=0, help="sample this many spectra (0 = all)")
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ce", default="", help="per-row collision energies: .npy or train.parquet")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    ce_of = None
    if args.ce.endswith(".npy"):
        ce_of = np.load(args.ce)
    elif args.ce:
        from casmi.candidates.learned import ce_instrument_columns

        ce_of, _ = ce_instrument_columns(args.ce)
    spectra, tables = load_events(Path(args.data), ce_of, args.max_spectra, args.seed)
    rng = np.random.default_rng(args.seed)
    iks = np.array(sorted({s["ik14"] for s in spectra}))
    hold = set(rng.choice(iks, int(len(iks) * args.holdout), replace=False))
    tr = [s for s in spectra if s["ik14"] not in hold]
    va = [s for s in spectra if s["ik14"] in hold]
    print(
        f"{len(spectra)} spectra, {len(iks)} structures; train {len(tr)} / holdout {len(va)};"
        f" loaded in {time.time() - t0:.0f}s; device {device}",
        flush=True,
    )
    # trivial baseline: the mean target distribution position-wise says little; report the
    # "uniform over events" cosine instead
    cfg = CleavageConfig(hidden=args.hidden, layers=args.layers)
    model = CleavageModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    btr, bva = Batcher(tr, tables, args.batch_size, args.seed), Batcher(va, tables, args.batch_size)
    print("before training:", evaluate(model, bva, device), flush=True)
    log = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t1, tot, n = time.time(), 0.0, 0
        for *inp, tgt in btr.batches(shuffle=True):
            inp = [t.to(device) for t in inp]
            tgt = tgt.to(device)
            logp = model(*inp)
            loss = -(tgt * torch.nan_to_num(logp, neginf=0.0)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(tgt)
            n += len(tgt)
        sched.step()
        ev = evaluate(model, bva, device)
        rec = {"epoch": ep, "train_loss": tot / max(1, n), **ev, "s": time.time() - t1}
        log.append(rec)
        print(
            f"epoch {ep}: loss {rec['train_loss']:.3f} | holdout cosine {ev['cosine']:.3f}"
            f" top1 {ev['top1_event']:.3f} top5-mass {ev['top5_mass']:.3f} | {rec['s']:.0f}s",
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

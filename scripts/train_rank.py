"""v7: Learned Physics (w256) fine-tuned for isomer ranking (user, 2026-11-23).

Besides reproducing its own spectra, the model learns that for a training molecule's spectrum
the TRUE structure must explain it better than same-formula isomers. Data: the usual event set
(artifacts/fragevents_full, the true molecules) and a decoy event set
(scripts/build_decoy_events.py: isomers' fragment events against the true molecule's spectra,
same spectrum rows, same columns plus ``query``).

Per spectrum and candidate the log-likelihood is the negative shared-budget cross-entropy of the
training loss (LL = sum over fragments of observed share x log predicted share + 'other');
per query, score = mean LL over the spectra all its candidates share (as the gate averages over
spectra), and

  loss = CE(true spectra) + comb CE + rank_weight x -log softmax(score / tau)[truth]

Held out: queries whose true molecule is held out (train_fragapp.held_out, as every trainer).
Reported per epoch (and before training): held-out ranking MRR among the true molecule and its
decoys (0-1, higher is better; ties counted against the truth), top-1 share, held-out curve CE.

    python scripts/train_rank.py --init artifacts/models/fragcurvecomb_w256/ep9.pt \
        --out artifacts/models/fragcurvecomb_v7/model.pt --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_fragapp import held_out  # noqa: E402
from train_fragapp_fast import build_cache, load_graphs, unpack  # noqa: E402

from casmi.models.ckpt import save_epoch  # noqa: E402
from casmi.models.fragapp import (  # noqa: E402
    CurveCombAppearance,
    pad_states,
    readout_curve_comb_dense,
)


class Data:
    """One event set's cache, on the device; rows filtered by spectrum quality."""

    def __init__(self, ev: Path, dev, quality: pd.DataFrame, neg_keep: float):
        if not (ev / "cache" / "rows.npz").exists():
            build_cache(ev, neg_keep)
        rz = dict(np.load(ev / "cache" / "rows.npz"))
        self.G, self.n_atoms, iks = load_graphs(ev / "cache" / "graphs.npz", dev)
        self.idx = {str(k): i for i, k in enumerate(iks)}
        mol, spec = rz["mol"], rz["row"]
        keep = quality.usable.to_numpy()[spec] & (quality.ce_steps.to_numpy()[spec] <= 1)
        order = np.argsort(mol, kind="stable")
        b = np.searchsorted(mol[order], np.arange(len(iks) + 1))
        self.rows_of = [order[b[i] : b[i + 1]] for i in range(len(iks))]
        self.rows_of = [ix[keep[ix]] for ix in self.rows_of]
        x = rz["x"].astype(np.float64)
        self.known = np.isfinite(x) & (x > 0)
        self.logx = np.where(self.known, np.log(np.where(self.known, x, 1.0)), 0.0).astype(np.float32)
        self.ctx = torch.as_tensor(rz["ctx"]).to(dev)
        self.bits, self.spec = rz["bits"], spec
        self.share, self.w, self.comb = rz["share"], rz["weight"], rz["comb"]
        self.has_comb = np.isfinite(self.comb).all(1)
        print(f"  {ev}: {len(mol)} rows, {len(iks)} molecules", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents_full")
    ap.add_argument("--decoys", default="artifacts/decoyevents")
    ap.add_argument("--init", default="artifacts/models/fragcurvecomb_w256/ep9.pt")
    ap.add_argument("--out", default="artifacts/models/fragcurvecomb_v7/model.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--queries", type=int, default=8, help="queries (truth + decoys) per batch")
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1.0, help="softmax temperature on the LL scores")
    ap.add_argument("--comb-weight", type=float, default=1.0)
    ap.add_argument("--neg-keep", type=float, default=0.2, help="cache: share of absent rows kept")
    ap.add_argument("--quality", default="artifacts/spectrum_quality.parquet")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many queries")
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device {dev}", flush=True)

    def T(x):
        return torch.as_tensor(x).to(dev)

    quality = pd.read_parquet(a.quality)
    TR = Data(Path(a.events), dev, quality, a.neg_keep)
    DE = Data(Path(a.decoys), dev, quality, a.neg_keep)
    qd = pd.read_parquet(Path(a.decoys) / "queries.parquet")
    qd = qd[qd["query"].isin(TR.idx) & qd.ik14.isin(DE.idx)]
    queries = []  # (truth index, [decoy indices])
    for qi, g in qd.groupby("query"):
        t_ = TR.idx[qi]
        if len(TR.rows_of[t_]):
            queries.append((qi, t_, [DE.idx[k] for k in g.ik14]))
    queries = queries[: a.limit or None]
    test = np.array([held_out(q[0]) for q in queries])
    tr_q = [q for q, h in zip(queries, test, strict=True) if not h]
    te_q = [q for q, h in zip(queries, test, strict=True) if h]
    print(f"{len(queries)} queries ({len(tr_q)} train / {len(te_q)} held out)", flush=True)

    ck = torch.load(a.init, map_location=dev, weights_only=False)
    arch = ck.get("arch", {"d": 256, "layers": 4})
    net = CurveCombAppearance(**arch).to(dev)
    net.load_state_dict(ck["state"])
    print(f"init {a.init} (epoch {ck.get('epoch')}), {sum(p.numel() for p in net.parameters()):,} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    def logs(D: Data, ms):
        """(row idx, log strengths, comb logits) per molecule of ``ms`` (one trunk call)."""
        at = torch.cat([D.G[m][0] for m in ms])
        offs = np.concatenate([[0], np.cumsum([int(D.n_atoms[m]) for m in ms])])
        ed = torch.cat([D.G[m][1] + int(offs[i]) for i, m in enumerate(ms)])
        bo = torch.cat([D.G[m][2] for m in ms])
        h = net.atom_states(at, ed, bo)
        hp, valid = pad_states(h, [int(D.n_atoms[m]) for m in ms])
        out = []
        for i, m in enumerate(ms):
            ix = D.rows_of[m]
            k = int(D.n_atoms[m])
            if not len(ix):
                out.append((ix, None, None))
                continue
            frag = T(unpack(D.bits[ix], k))[None]
            ls, cl = readout_curve_comb_dense(
                net, hp[i : i + 1, :k], valid[i : i + 1, :k], D.G[m][3][None], frag,
                D.ctx[ix][None], T(D.logx[ix])[None], T(D.known[ix])[None],
            )  # fmt: skip
            out.append((ix, ls[0], cl[0]))
        return out

    def spec_ll(D: Data, ix, ls):
        """-> (spectrum ids, per-spectrum log-likelihood tensor) (negative training CE)."""
        sp = D.spec[ix]
        u, inv = np.unique(sp, return_inverse=True)
        inv_t = T(inv)
        s_obs = T(D.share[ix]).double()
        lw = ls.double() + torch.log(T(D.w[ix]).double())
        oth = net.other.double()
        mx = torch.full((len(u),), -1e9, dtype=torch.float64, device=dev).scatter_reduce(
            0, inv_t, lw, reduce="amax"
        )
        mx = torch.maximum(mx, oth.detach())
        z = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(
            0, inv_t, torch.exp(lw - mx[inv_t])
        ) + torch.exp(oth - mx)
        logz = torch.log(z) + mx
        tot = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(0, inv_t, s_obs)
        ll = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(
            0, inv_t, s_obs * (ls.double() - logz[inv_t])
        ) + (1 - tot).clamp(min=0) * (oth - logz)
        return u, ll

    def comb_ce(D: Data, ix, cl):
        j = np.flatnonzero(D.has_comb[ix])
        if not len(j):
            return None
        q = T(D.comb[ix[j]])
        q = q / q.sum(-1, keepdim=True).clamp(min=1e-9)
        return -(q * torch.log_softmax(cl[j], -1)).sum(-1).mean()

    def batch_terms(qs):
        """-> (curve CE mean, comb CE mean, rank loss mean, [(rank of truth, n candidates)])."""
        tl = logs(TR, [q[1] for q in qs])
        flat = [d for q in qs for d in q[2]]
        dl = logs(DE, flat)
        ce, cc, rk, ranks = [], [], [], []
        p = 0
        for (_, _, dec), (ix, ls, cl) in zip(qs, tl, strict=True):
            dd = dl[p : p + len(dec)]
            p += len(dec)
            if ls is None:
                continue
            u, ll = spec_ll(TR, ix, ls)
            ce.append(-ll.mean())
            c_ = comb_ce(TR, ix, cl)
            if c_ is not None:
                cc.append(c_)
            # candidates' LL on the truth's spectra (decoys: same spectrum rows)
            cand = [dict(zip(u.tolist(), ll))]
            for dix, dls, _ in dd:
                if dls is None:
                    continue
                du, dll = spec_ll(DE, dix, dls)
                cand.append(dict(zip(du.tolist(), dll)))
            if len(cand) < 2:
                continue
            common = set(cand[0])
            for c in cand[1:]:
                common &= set(c)
            if not common:
                continue
            common = sorted(common)
            sc = torch.stack([torch.stack([c[s] for s in common]).mean() for c in cand])
            rk.append(-torch.log_softmax(sc / a.tau, 0)[0])
            v = sc.detach().cpu().numpy()
            ranks.append((1 + int((v[1:] >= v[0]).sum()), len(v)))
        mean = lambda xs: torch.stack(xs).mean() if xs else torch.zeros((), device=dev)  # noqa: E731
        return mean(ce), mean(cc), mean(rk), ranks

    def evaluate(qs):
        net.eval()
        ce = cc = rk = 0.0
        nb, ranks = 0, []
        with torch.no_grad():
            for b in range(0, len(qs), a.queries):
                c1, c2, c3, r = batch_terms(qs[b : b + a.queries])
                ce, cc, rk, nb = ce + float(c1), cc + float(c2), rk + float(c3), nb + 1
                ranks += r
        r = np.array(ranks) if ranks else np.zeros((0, 2))
        mrr = float((1 / r[:, 0]).mean()) if len(r) else np.nan
        top1 = float((r[:, 0] == 1).mean()) if len(r) else np.nan
        return dict(ce=ce / max(nb, 1), comb=cc / max(nb, 1), rank=rk / max(nb, 1), mrr=mrr, top1=top1, n=len(r))

    def show(tag, e):
        print(
            f"  {tag}: held-out ranking MRR {e['mrr']:.4f}, top-1 {e['top1']:.3f} (n={e['n']}, "
            f"truth vs {np.mean([len(q[2]) for q in te_q]):.1f} decoys)  rank loss {e['rank']:.4f}  "
            f"curve CE {e['ce']:.4f}  comb CE {e['comb']:.4f}",
            flush=True,
        )

    e0 = evaluate(te_q)
    show("before training", e0)
    rng = np.random.default_rng(0)
    best = np.inf
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(len(tr_q))
        t0, tot, nb = time.time(), 0.0, 0
        for b in range(0, len(perm), a.queries):
            qs = [tr_q[i] for i in perm[b : b + a.queries]]
            c1, c2, c3, _ = batch_terms(qs)
            loss = c1 + a.comb_weight * c2 + a.rank_weight * c3
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        sched.step()
        e = evaluate(te_q)
        mark = e["rank"] < best - 1e-5
        if mark:
            best = e["rank"]
        save_epoch(a.out, net, opt, ep + 1, e, best=bool(mark), arch=arch)
        show(f"epoch {ep + 1} (train loss {tot / max(nb, 1):.4f}, {time.time() - t0:.0f} s){' *' if mark else ''}", e)
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print(f"  time limit ({a.max_minutes:.0f} min) reached")
            break
    print(f"best held-out rank loss {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()

"""Learned Physics fine-tuned on its own spectra's largest peaks (user, 2026-11-24).

The ceiling test (scripts/topk_ceiling.py) showed that the 3 largest peaks per spectrum carry
the within-formula ranking (0.93 with measured spectra), and that size errors up to a factor of
~3 cost little, while our model misses positions (true fragments with almost no intensity).
So besides the spectrum cross-entropy, the model pays when a top peak's fragment gets far too
little of the budget:

  top-peak term = sum over the top K rows of a spectrum (by observed share, clean pieces only)
                  of q_r * softplus(beta * (log(q_r / TOL) - log p_r)) / beta

p_r = the row's predicted share of the spectrum (shared budget incl. 'other', as in the
cross-entropy), q_r its observed share, TOL = 3: within a factor of 3 the term is ~0. Smooth
(softplus), so differentiable everywhere. Top-K selection and the piece-peak assignment come
from the data and need no gradient. Only pieces with a clean peak (only this piece explains it;
those have a finite comb target) take part: a shared peak's intensity is split equally among
its contenders in the events, and forcing every contender up would be wrong.

No decoys, so no library-vs-COCONUT shortcut (v7). Constraint (user, 2026-11-24: walk the
ridge): held-out curve cross-entropy must stay within --ce-slack of the initial model's; when
an epoch exceeds it, the top-peak weight is halved for the next epoch.

  loss = curve CE + comb CE + w_top * top-peak term

Reported per epoch (and before training), on held-out molecules: curve CE (lower is better),
comb CE, top-peak term, and the top-3 hit rate: the share of clean top-3 rows predicted at
>= 1/TOL of their observed share (0-1, higher is better). Best checkpoint: highest hit rate
among epochs that meet the constraint.

    python scripts/train_toppeak.py --init artifacts/models/fragcurvecomb_w256/ep9.pt \
        --out artifacts/models/fragcurvecomb_top3/model.pt --device cuda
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
from train_fragapp_fast import unpack  # noqa: E402
from train_rank import Data  # noqa: E402

from casmi.models.ckpt import save_epoch  # noqa: E402
from casmi.models.fragapp import CurveCombAppearance, pad_states, readout_curve_comb_dense  # noqa: E402


def top_rows(D: Data, k: int) -> np.ndarray:
    """Bool per cache row: among the k largest observed shares of its spectrum (share > 0)."""
    df = pd.DataFrame({"spec": D.spec, "share": D.share})
    df = df[df.share > 0]
    r = df.groupby("spec").share.rank(ascending=False, method="first")
    out = np.zeros(len(D.spec), bool)
    out[r.index[r <= k].to_numpy()] = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents_full")
    ap.add_argument("--init", default="artifacts/models/fragcurvecomb_w256/ep9.pt")
    ap.add_argument("--out", default="artifacts/models/fragcurvecomb_top3/model.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--mols", type=int, default=32, help="molecules per batch")
    ap.add_argument("--k", type=int, default=3, help="top rows per spectrum")
    ap.add_argument("--tol", type=float, default=3.0, help="no penalty within this factor")
    ap.add_argument("--beta", type=float, default=4.0, help="softplus sharpness")
    ap.add_argument("--top-weight", type=float, default=1.0)
    ap.add_argument("--comb-weight", type=float, default=1.0)
    ap.add_argument("--ce-slack", type=float, default=0.02, help="allowed held-out CE rise")
    ap.add_argument("--neg-keep", type=float, default=0.2)
    ap.add_argument("--quality", default="artifacts/spectrum_quality.parquet")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many molecules")
    ap.add_argument("--attention", action="store_true",
                    help="cut-atom attention in the intensity head (zero-initialised; fragapp int_att)")
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device {dev}", flush=True)

    def T(x):
        return torch.as_tensor(x).to(dev)

    D = Data(Path(a.events), dev, pd.read_parquet(a.quality), a.neg_keep)
    top = top_rows(D, a.k)
    clean_top = top & D.has_comb
    print(f"top-{a.k} rows: {top.sum():,}, of them clean pieces {clean_top.sum():,} "
          f"({clean_top.sum() / max(top.sum(), 1):.2f})", flush=True)
    iks = sorted(D.idx, key=D.idx.get)
    mols = [i for i, ik in enumerate(iks) if len(D.rows_of[i])][: a.limit or None]
    test = np.array([held_out(iks[m]) for m in mols])
    tr_m = [m for m, h in zip(mols, test, strict=True) if not h]
    te_m = [m for m, h in zip(mols, test, strict=True) if h]
    print(f"{len(mols)} molecules ({len(tr_m)} train / {len(te_m)} held out)", flush=True)

    ck = torch.load(a.init, map_location=dev, weights_only=False)
    arch = dict(ck.get("arch", {"d": 256, "layers": 4}))
    if a.attention:
        arch["int_att"] = True
    net = CurveCombAppearance(**arch).to(dev)
    missing, unexpected = net.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith("int_") for k in missing), (missing, unexpected)
    if missing:
        print(f"new (zero-initialised output): {sorted({k.split('.')[0] for k in missing})}")
    print(f"init {a.init} (epoch {ck.get('epoch')}), {sum(p.numel() for p in net.parameters()):,} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    log_tol = float(np.log(a.tol))

    def batch_terms(ms):
        """-> (curve CE, comb CE, top-peak term, hits, n clean top rows) for molecules ``ms``."""
        at = torch.cat([D.G[m][0] for m in ms])
        offs = np.concatenate([[0], np.cumsum([int(D.n_atoms[m]) for m in ms])])
        ed = torch.cat([D.G[m][1] + int(offs[i]) for i, m in enumerate(ms)])
        bo = torch.cat([D.G[m][2] for m in ms])
        hp, valid = pad_states(net.atom_states(at, ed, bo), [int(D.n_atoms[m]) for m in ms])
        ce, cc, tp = [], [], []
        hits = n_top = 0
        for i, m in enumerate(ms):
            ix = D.rows_of[m]
            k = int(D.n_atoms[m])
            ls, cl = readout_curve_comb_dense(
                net, hp[i : i + 1, :k], valid[i : i + 1, :k], D.G[m][3][None], T(unpack(D.bits[ix], k))[None],
                D.ctx[ix][None], T(D.logx[ix])[None], T(D.known[ix])[None],
            )  # fmt: skip
            ls, cl = ls[0].double(), cl[0]
            u, inv = np.unique(D.spec[ix], return_inverse=True)
            inv_t = T(inv)
            s_obs = T(D.share[ix]).double()
            lw = ls + torch.log(T(D.w[ix]).double())
            oth = net.other.double()
            mx = torch.full((len(u),), -1e9, dtype=torch.float64, device=dev).scatter_reduce(
                0, inv_t, lw, reduce="amax"
            )
            mx = torch.maximum(mx, oth.detach())
            z = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(
                0, inv_t, torch.exp(lw - mx[inv_t])
            ) + torch.exp(oth - mx)
            logz = torch.log(z) + mx
            logp = ls - logz[inv_t]  # predicted log share of each row in its spectrum
            tot = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(0, inv_t, s_obs)
            ll = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(
                0, inv_t, s_obs * logp
            ) + (1 - tot).clamp(min=0) * (oth - logz)
            ce.append(-ll.mean())
            j = np.flatnonzero(D.has_comb[ix])
            if len(j):
                q = T(D.comb[ix[j]])
                q = q / q.sum(-1, keepdim=True).clamp(min=1e-9)
                cc.append(-(q * torch.log_softmax(cl[j], -1)).sum(-1).mean())
            t = np.flatnonzero(clean_top[ix])
            if len(t):
                qt = s_obs[t]
                gap = torch.log(qt) - log_tol - logp[t]  # > 0: below 1/TOL of the observed share
                term = qt * torch.nn.functional.softplus(a.beta * gap) / a.beta
                # per spectrum, then averaged over the molecule's spectra
                per = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(0, inv_t[t], term)
                tp.append(per[torch.unique(inv_t[t])].mean())
                hits += int((gap.detach() <= 0).sum())
                n_top += len(t)
        mean = lambda xs: torch.stack(xs).mean() if xs else torch.zeros((), device=dev)  # noqa: E731
        return mean(ce), mean(cc), mean(tp), hits, n_top

    def evaluate(ms):
        net.eval()
        s = np.zeros(3)
        nb = hits = n = 0
        with torch.no_grad():
            for b in range(0, len(ms), a.mols):
                c1, c2, c3, h, k = batch_terms(ms[b : b + a.mols])
                s += [float(c1), float(c2), float(c3)]
                nb, hits, n = nb + 1, hits + h, n + k
        s /= max(nb, 1)
        return dict(ce=s[0], comb=s[1], top=s[2], hit=hits / max(n, 1), n=n)

    def show(tag, e, w):
        print(
            f"  {tag}: held-out curve CE {e['ce']:.4f}  comb CE {e['comb']:.4f}  top-peak term "
            f"{e['top']:.4f}  top-{a.k} hit rate {e['hit']:.3f} (n={e['n']})  w_top {w:g}",
            flush=True,
        )

    w_top = a.top_weight
    e0 = evaluate(te_m)
    ce_cap = e0["ce"] + a.ce_slack
    show("before training", e0, w_top)
    print(f"  constraint: held-out curve CE <= {ce_cap:.4f}", flush=True)
    rng = np.random.default_rng(0)
    best = -np.inf
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(len(tr_m))
        t0, tot, nb = time.time(), 0.0, 0
        for b in range(0, len(perm), a.mols):
            c1, c2, c3, _, _ = batch_terms([tr_m[i] for i in perm[b : b + a.mols]])
            loss = c1 + a.comb_weight * c2 + w_top * c3
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        sched.step()
        e = evaluate(te_m)
        ok = e["ce"] <= ce_cap
        mark = ok and e["hit"] > best + 1e-6
        if mark:
            best = e["hit"]
        e |= {"w_top": w_top, "constraint_ok": ok}
        save_epoch(a.out, net, opt, ep + 1, e, best=bool(mark), arch=arch)
        tag = f"epoch {ep + 1} (train loss {tot / max(nb, 1):.4f}, {time.time() - t0:.0f} s)"
        show(tag + (" *" if mark else "") + ("" if ok else " CE above cap"), e, w_top)
        if not ok:
            w_top /= 2
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print(f"  time limit ({a.max_minutes:.0f} min) reached")
            break
    print(f"best held-out top-{a.k} hit rate {best:.4f} (within the CE constraint) -> {a.out}")


if __name__ == "__main__":
    main()

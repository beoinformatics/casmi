"""Peak-isomer sub-challenge, learned forward model: predict a piece's H-shift profile from its
structure, so pieces never seen in training can be scored too (the long tail).

Model: Morgan count fingerprint of the piece (radius 2, 512 bits; cut atoms show as atoms with
fewer neighbours than their H count implies) + depth, polarity, energy group, size -> MLP ->
softmax over the 7 H shifts. Loss: cross-entropy against the observed intensity shares
q = v / sum v. Score of a candidate piece for an observed cluster: sum_k q_k log p_k (scaled by a
temperature fitted on the training split), plus an optional log-frequency prior.

Evaluation (same structure split as scripts/peak_isomer_bench.py):
  closed   candidates = identities with >= 3 training examples of the formula (bench's setting)
  open     candidates = every identity of the formula seen anywhere in the cluster data
           (train or test); unseen ones get the smoothed prior

  python scripts/peak_profile_model.py
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from casmi.models.ckpt import save_epoch

sys.path.insert(0, str(Path(__file__).parent))
from peak_isomer_bench import KN, egroup, is_test, rank_of  # noqa: E402

RDLogger.DisableLog("rdApp.*")
from casmi.models.peakprofile import NBITS, Net, context, piece_fps  # noqa: E402


def rng_perm(x: np.ndarray) -> np.ndarray:
    return np.random.default_rng(0).permutation(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", default="artifacts/peakiso/clusters")
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--min-train", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4, help="epochs without held-out gain")
    ap.add_argument("--out", default="artifacts/peakiso/profile_model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{a.clusters}/part_*.parquet")))
    v = d[[f"v_{k}" for k in KN]].to_numpy(float)
    d = d[v.sum(1) > 0].reset_index(drop=True)
    v = d[[f"v_{k}" for k in KN]].to_numpy(np.float32)
    q = v / v.sum(1, keepdims=True)
    d["test"] = [is_test(x, a.test_share) for x in d.ik14]
    d["cal"] = np.array([is_test(x, a.test_share + 0.1) for x in d.ik14]) & ~d.test.to_numpy()
    d["g"] = d.pol + "|" + d.formula
    d["eg"] = egroup(d.ebin)
    # one fingerprint per distinct identity
    uid, inv = np.unique(d.ident.to_numpy(), return_inverse=True)
    fp = piece_fps(list(uid))
    heavy = d.groupby("ident").n_heavy.first().reindex(uid).to_numpy()
    depth = d.groupby("ident").depth.min().reindex(uid).to_numpy()
    print(f"{len(d)} clusters, {len(uid)} identities; train {int((~d.test).sum())}")

    def inputs(ids, pol, eg):
        return torch.from_numpy(
            np.concatenate([fp[ids], context(depth[ids], pol, eg, heavy[ids])], 1)
        )

    tr = np.flatnonzero(~d.test.to_numpy() & ~d.cal.to_numpy())
    net = Net(NBITS + 7)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    X = inputs(inv[tr], d.pol.to_numpy()[tr], d.eg.to_numpy()[tr])
    Q = torch.from_numpy(q[tr])
    # held-out loss per epoch on the calibration structures (never trained on); keep the best
    va = np.flatnonzero(d.cal.to_numpy())
    Xva = inputs(inv[va], d.pol.to_numpy()[va], d.eg.to_numpy()[va])
    Qva = torch.from_numpy(q[va])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best_ce, best_state, best_ep, stale = np.inf, None, 0, 0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(tr))
        tot = 0.0
        for b in range(0, len(tr), 512):
            i = perm[b : b + 512]
            loss = -(Q[i] * torch.log_softmax(net(X[i]), -1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(i)
        sched.step()
        net.eval()
        with torch.no_grad():
            ce_va = float(-(Qva * torch.log_softmax(net(Xva), -1)).sum(1).mean())
        mark = ""
        if ce_va < best_ce - 1e-4:
            best_ce, best_ep, stale = ce_va, ep + 1, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            mark = " *"
        else:
            stale += 1
        print(
            f"  epoch {ep + 1}: train CE {tot / len(tr):.4f}  held-out CE {ce_va:.4f}{mark}",
            flush=True,
        )
        save_epoch(a.out, net, opt, ep + 1, {"ce_va": ce_va}, best=mark != "")
        if stale >= a.patience:
            print(f"  early stop: no held-out improvement for {a.patience} epochs", flush=True)
            break
    net.load_state_dict(best_state)
    print(f"best epoch {best_ep}: held-out CE {best_ce:.4f}")
    net.eval()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "nbits": NBITS, "hidden": 256}, a.out)
    te = np.flatnonzero(d.test.to_numpy())
    with torch.no_grad():
        Xte = inputs(inv[te], d.pol.to_numpy()[te], d.eg.to_numpy()[te])
        ce_te = -(torch.from_numpy(q[te]) * torch.log_softmax(net(Xte), -1)).sum(1).mean()
    qbar = q[tr].mean(0)
    ce0 = -(q[te] * np.log(qbar)).sum(1).mean()
    print(f"test CE {float(ce_te):.4f}  (constant mean profile: {ce0:.4f})")

    # candidate pools
    trd = d.iloc[tr]
    cnt = trd.groupby(["g", "ident"]).size()
    closed = {
        g: list(x.index.get_level_values(1)) for g, x in cnt[cnt >= a.min_train].groupby(level=0)
    }
    allid = d.groupby("g").ident.unique()
    idx_of = {s: i for i, s in enumerate(uid)}

    def scores(j, ids):
        ii = np.array([idx_of[s] for s in ids])
        n = len(ii)
        x = inputs(ii, np.repeat(d.pol.iat[j], n), np.repeat(d.eg.iat[j], n))
        with torch.no_grad():
            lp = torch.log_softmax(net(x), -1).numpy()
        ll = (lp * q[j]).sum(1)
        c = np.array([cnt.get((d.g.iat[j], s), 0) for s in ids], float)
        return ll, c

    def prior_term(c: np.ndarray, lam: float, beta: float) -> np.ndarray:
        """Gated prior (user, 2026-11-21: "seen in training" is known at inference): a piece seen
        in training gets lam log(count); an unseen one a fitted constant beta instead."""
        return np.where(c > 0, lam * np.log(np.maximum(c, 1.0)), beta)

    # weights of the profile term and the prior, fitted on held-out training structures (cal)
    cal = np.flatnonzero(d.cal.to_numpy())
    fit = [j for j in rng_perm(cal)[:4000] if len(allid[d.g.iat[j]]) >= 2]
    cache = []
    for j in fit:
        pool = list(allid[d.g.iat[j]])
        cache.append((*scores(j, pool), pool.index(d.ident.iat[j])))

    def post(s_: np.ndarray, eps: float) -> np.ndarray:
        """softmax, then pseudocounts: eps of the mass spread uniformly over the candidates"""
        p = np.exp(s_ - s_.max())
        return (1 - eps) * p / p.sum() + eps / len(p)

    def fit_lp(t, lam, beta, eps):
        return sum(
            np.log(post(prior_term(c, lam, beta) + t * ll, eps)[true]) for ll, c, true in cache
        )

    grid = [
        (t, lam, beta, eps)
        for t in (0.5, 0.7, 1.0, 1.4, 2.0, 3.0)
        for lam in (0.0, 0.1, 0.25, 0.5, 1.0)
        for beta in (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0)
        for eps in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
        if not (lam == 0.0 and beta != 0.0)
    ]
    lps = [fit_lp(*g) for g in grid]
    best_t, lam, beta, eps = grid[int(np.argmax(lps))]
    lp0 = fit_lp(best_t, lam, beta, 0.0)
    nog = max(lp for g, lp in zip(grid, lps, strict=True) if g[1] == 0.0)
    print(
        f"profile temperature {best_t}, prior weight {lam}, unseen offset {beta}, pseudocount "
        f"share {eps} (fitted on {len(fit)} held-out examples; mean log P(truth) "
        f"{max(lps) / len(cache):.3f}; without pseudocounts {lp0 / len(cache):.3f}; "
        f"without prior {nog / len(cache):.3f})"
    )
    rng = np.random.default_rng(0)
    rows = []
    for j in te:
        g, ident = d.g.iat[j], d.ident.iat[j]
        for setting, pool in (("closed", closed.get(g, [])), ("open", list(allid[g]))):
            if len(pool) < 2 or ident not in pool:
                continue
            ll, c = scores(j, pool)
            prior = np.log(c + 0.5)
            t = pool.index(ident)
            s = prior_term(c, lam, beta) + best_t * ll
            p0 = post(s, 0.0)
            p = post(s, eps)
            rows.append(
                {
                    "setting": setting,
                    "n": len(pool),
                    "seen": cnt.get((g, ident), 0) > 0,
                    "depth": d.depth.iat[j],
                    "chance": np.mean(1.0 / np.arange(1, len(pool) + 1)),
                    "prior": 1 / rank_of(prior, t),
                    "model": 1 / rank_of(ll, t),
                    "prior+model": 1
                    / rank_of(0.1 * prior + best_t * ll, t),  # previous run: ungated, 0.1
                    "gated": 1 / rank_of(s, t),
                    "top1": float(np.argmax(s) == t),  # gated
                    "p_top": float(p.max()),
                    "p_true": float(p[t]),
                    "p_top0": float(p0.max()),
                    "p_true0": float(p0[t]),
                }
            )
    r = pd.DataFrame(rows)
    cols = ["chance", "prior", "model", "prior+model", "gated", "top1"]
    print("\nMRR by setting (open: unseen = identity has no training example)")
    print(
        r.groupby("setting")[cols]
        .mean()
        .round(3)
        .assign(n=r.groupby("setting").size(), cand=r.groupby("setting").n.median())
    )
    o = r[r.setting == "open"]
    print("\nopen set, by whether the true identity was seen in training")
    print(o.groupby("seen")[cols].mean().round(3).assign(n=o.groupby("seen").size()))
    print("\nopen set, by depth")
    print(o.groupby("depth")[cols].mean().round(3).assign(n=o.groupby("depth").size()))
    idx = rng.integers(0, len(o), (2000, len(o)))
    for x, y in (("model", "chance"), ("prior+model", "prior"), ("gated", "model")):
        dd = (o[x] - o[y]).to_numpy()
        lo, hi = np.percentile(dd[idx].mean(1), [2.5, 97.5])
        print(f"open: {x} - {y}: {dd.mean():+.3f} ({lo:+.3f} .. {hi:+.3f})")
    bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
    for tag, col, pt in (("without", "p_top0", "p_true0"), ("with", "p_top", "p_true")):
        print(f"\nopen set calibration of the top candidate, {tag} pseudocounts")
        x = o.assign(pb=pd.cut(o[col], bins))
        c = x.groupby("pb", observed=True).agg(
            n=(col, "size"), stated=(col, "mean"), actual=("top1", "mean")
        )
        ece = (c.n * (c.stated - c.actual).abs()).sum() / c.n.sum()
        print(c.round(3).to_string())
        print(f"  calibration error {ece:.3f}; mean log P(truth) {np.log(o[pt]).mean():.3f}")


if __name__ == "__main__":
    main()

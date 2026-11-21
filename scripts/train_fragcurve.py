"""Train the breakdown-curve appearance model (casmi.models.fragapp.CurveAppearance) on
per-molecule fragment events with observed intensity shares (scripts/build_fragment_events.py,
artifacts/fragevents_v2).

Per spectrum, the molecule's sampled fragments (re-weighted for negative sampling) and one
'unexplained' slot share the spectrum's intensity: predicted share = softmax of log strength
(the curve at the spectrum's energy). Loss: cross-entropy of observed vs predicted shares
(observed unexplained share = 1 - sum of the fragments' shares). Held out: 10 % of molecules.
Reported per epoch: held-out loss and the within-molecule energy shift of the predicted share-
weighted fragment mass (pairs of spectra of one molecule, energy >= 1.3x), observed vs predicted.

  python scripts/train_fragcurve.py --out artifacts/models/fragcurve_v1/model.pt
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
from train_fragapp_fast import build_cache, held_out, unpack  # noqa: E402

from casmi.models.ckpt import save_epoch  # noqa: E402
from casmi.models.fragapp import (  # noqa: E402
    CurveAppearance,
    CurveCombAppearance,
    pad_states,
    readout_curve_comb_dense,
    readout_curve_dense,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="artifacts/fragevents_v2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--mols", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--share", type=float, default=1.0)
    ap.add_argument(
        "--all-energies",
        action="store_true",
        help="keep stepped-energy spectra (default: single-energy spectra only, user 2026-11-21)",
    )
    ap.add_argument("--init", default="", help="start from this checkpoint's weights")
    ap.add_argument(
        "--comb-weight",
        type=float,
        default=0.0,
        help="> 0: second head for H-shift combs (clean pieces), loss weight",
    )
    ap.add_argument("--out", default="artifacts/models/fragcurve_v1/model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    ev = Path(a.events)
    if not (ev / "cache" / "rows.npz").exists():
        build_cache(ev)
    rz = dict(np.load(ev / "cache" / "rows.npz"))
    gz = np.load(ev / "cache" / "graphs.npz")
    n_atoms, iks = gz["n_atoms"], gz["iks"]
    G = []
    for i in range(len(iks)):
        n = int(n_atoms[i])
        adj = np.unpackbits(gz[f"j{i}"], axis=1)[:, :n].astype(np.float32)
        G.append(
            (
                torch.from_numpy(gz[f"a{i}"]),
                torch.from_numpy(gz[f"e{i}"]),
                torch.from_numpy(gz[f"b{i}"]),
                torch.from_numpy(adj),
            )
        )
    mol, spec = rz["mol"], rz["row"]
    order = np.argsort(mol, kind="stable")
    bounds = np.searchsorted(mol[order], np.arange(len(iks) + 1))
    rows_of = [order[bounds[i] : bounds[i + 1]] for i in range(len(iks))]
    q = pd.read_parquet("artifacts/spectrum_quality.parquet")
    keep = q.usable.to_numpy()[spec]  # no low-precision or noise-dominated spectra
    if not a.all_energies:  # stepped-energy merges out: one unambiguous energy per spectrum
        keep &= q.ce_steps.to_numpy()[spec] <= 1
    rows_of = [ix[keep[ix]] for ix in rows_of]
    print(
        f"quality filter (usable{'' if a.all_energies else ', single energy'}): "
        f"{keep.mean():.2f} of rows kept",
        flush=True,
    )
    test = np.array([held_out(str(ik)) for ik in iks])
    use = np.random.default_rng(1).random(len(iks)) < a.share
    tr_m, te_m = np.flatnonzero(~test & use), np.flatnonzero(test & use)
    X = rz["x"].astype(np.float64)
    KNOWN = np.isfinite(X) & (X > 0)
    LOGX = np.where(KNOWN, np.log(np.where(KNOWN, X, 1.0)), 0.0).astype(np.float32)
    SHARE, W, CTX = rz["share"], rz["weight"], torch.from_numpy(rz["ctx"])
    SIZE = rz["size"]
    print(
        f"{len(mol)} rows, {len(iks)} molecules; {len(tr_m)} train / {len(te_m)} held out; "
        f"energy known for {KNOWN.mean():.2f} of rows",
        flush=True,
    )
    use_comb = a.comb_weight > 0
    net = CurveCombAppearance() if use_comb else CurveAppearance()
    if a.init:
        st = torch.load(a.init, map_location="cpu", weights_only=False)["state"]
        missing, _ = net.load_state_dict(st, strict=False)
        print(f"warm start from {a.init} (new: {sorted({k.split('.')[0] for k in missing})})")
    COMB = rz.get("comb")
    if use_comb:
        has = np.isfinite(COMB).all(1)
        tr_rows = np.concatenate([rows_of[m] for m in tr_m])
        q_mean = COMB[tr_rows[has[tr_rows]]].mean(0)
        print(f"comb targets on {has.mean():.3f} of rows", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    def molecule_logs(ms):
        """log strengths for all rows of molecules ``ms`` -> list of (row idx, tensor)."""
        at = torch.cat([G[m][0] for m in ms])
        offs = np.concatenate([[0], np.cumsum([int(n_atoms[m]) for m in ms])])
        ed = torch.cat([G[m][1] + int(offs[i]) for i, m in enumerate(ms)])
        bo = torch.cat([G[m][2] for m in ms])
        h = net.atom_states(at, ed, bo)
        hp, valid = pad_states(h, [int(n_atoms[m]) for m in ms])
        out = []
        for i, m in enumerate(ms):
            ix = rows_of[m]
            k = int(n_atoms[m])
            frag = torch.from_numpy(unpack(rz["bits"][ix], k))[None]
            args = (
                net,
                hp[i : i + 1, :k],
                valid[i : i + 1, :k],
                G[m][3][None],
                frag,
                CTX[ix][None],
                torch.from_numpy(LOGX[ix])[None],
                torch.from_numpy(KNOWN[ix])[None],
            )
            if use_comb:
                ls, cl = readout_curve_comb_dense(*args)
                out.append((ix, ls[0], cl[0]))
            else:
                out.append((ix, readout_curve_dense(*args)[0], None))
        return out

    def comb_loss(ix, cl):
        """Cross-entropy of observed vs predicted H-shift shares on clean pieces (sum, count)."""
        if cl is None:
            return 0.0, 0
        j = np.flatnonzero(has[ix])
        if not len(j):
            return 0.0, 0
        q = torch.from_numpy(COMB[ix[j]])
        return -(q * torch.log_softmax(cl[j], -1)).sum(), len(j)

    def spectrum_loss(ix, ls):
        """Shared-budget cross-entropy, summed over the molecule's spectra; and their count."""
        sp = spec[ix]
        u, inv = np.unique(sp, return_inverse=True)
        inv_t = torch.from_numpy(inv)
        w = torch.from_numpy(W[ix])
        s_obs = torch.from_numpy(SHARE[ix]).double()
        lw = ls.double() + torch.log(w.double())  # weighted (sampled negatives stand for many)
        mx = torch.full((len(u),), -1e9, dtype=torch.float64).scatter_reduce(
            0, inv_t, lw, reduce="amax"
        )
        mx = torch.maximum(mx, net.other.double().detach())
        z = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv_t, torch.exp(lw - mx[inv_t]))
        z = z + torch.exp(net.other.double() - mx)
        logz = torch.log(z) + mx
        tot_obs = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv_t, s_obs)
        other_obs = (1 - tot_obs).clamp(min=0)
        ce = (
            -(s_obs * (ls.double() - logz[inv_t])).sum()
            - (other_obs * (net.other.double() - logz)).sum()
        )
        return ce, len(u)

    def evaluate(mols):
        net.eval()
        tot, n = 0.0, 0
        comb_tot, comb_n, comb_base = 0.0, 0, 0.0
        shift_o, shift_p = [], []
        with torch.no_grad():
            for b in range(0, len(mols), 16):
                for ix, ls, cl in molecule_logs(mols[b : b + 16]):
                    ce, k = spectrum_loss(ix, ls)
                    tot += float(ce)
                    n += k
                    cc, kc = comb_loss(ix, cl)
                    comb_tot += float(cc)
                    comb_n += kc
                    if kc:
                        q = COMB[ix[has[ix]]]
                        comb_base += float(-(q * np.log(q_mean)).sum())
                    # within-molecule energy shift of the share-weighted fragment size
                    sp = spec[ix]
                    per = {}
                    for s_ in np.unique(sp):
                        j = sp == s_
                        if not KNOWN[ix][j].any():
                            continue
                        lw = ls.numpy()[j] + np.log(W[ix][j])
                        p = np.exp(lw - lw.max())
                        p /= p.sum()
                        so = SHARE[ix][j]
                        sz = SIZE[ix][j]
                        if so.sum() <= 0:
                            continue
                        per[s_] = (
                            float(X[ix][j][0]),
                            float((so * sz).sum() / so.sum()),
                            float((p * sz).sum()),
                        )
                    vals = list(per.values())
                    for i1 in range(len(vals)):
                        for i2 in range(len(vals)):
                            if vals[i2][0] > 1.3 * vals[i1][0]:
                                shift_o.append(vals[i2][1] - vals[i1][1])
                                shift_p.append(vals[i2][2] - vals[i1][2])
        so, sp_ = np.array(shift_o), np.array(shift_p)
        agree = float((np.sign(so) == np.sign(sp_)).mean()) if len(so) else np.nan
        comb = (comb_tot / comb_n, comb_base / comb_n) if comb_n else (np.nan, np.nan)
        return tot / max(n, 1), float(np.median(so)), float(np.median(sp_)), agree, len(so), comb

    rng = np.random.default_rng(0)
    best, best_ep, stale = np.inf, 0, 0
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(tr_m)
        tot, n, t0 = 0.0, 0, time.time()
        for b in range(0, len(perm), a.mols):
            loss, k, closs, ck = 0.0, 0, 0.0, 0
            for ix, ls, cl in molecule_logs(perm[b : b + a.mols]):
                ce, kk = spectrum_loss(ix, ls)
                loss = loss + ce
                k += kk
                cc, kc = comb_loss(ix, cl)
                closs = closs + cc
                ck += kc
            loss = loss / max(k, 1)
            if ck:
                loss = loss + a.comb_weight * closs / ck
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * k
            n += k
        sched.step()
        ce, s_obs, s_pred, agree, npair, (cce, cbase) = evaluate(te_m)
        crit = ce + (a.comb_weight * cce if use_comb else 0.0)
        mark = " *" if crit < best - 1e-5 else ""
        if mark:
            best, best_ep, stale = crit, ep + 1, 0
        else:
            stale += 1
        save_epoch(
            a.out,
            net,
            opt,
            ep + 1,
            {"ce": ce, "shift_pred": s_pred, "comb_ce": cce},
            best=bool(mark),
        )
        print(
            f"  epoch {ep + 1}: train CE {tot / max(n, 1):.4f}  held-out CE {ce:.4f}{mark}  "
            f"energy shift of fragment size (atoms), {npair} pairs: observed {s_obs:+.2f}, "
            f"predicted {s_pred:+.2f}, same direction {agree:.2f}"
            + (f"  comb CE {cce:.4f} (constant {cbase:.4f})" if use_comb else "")
            + f"  ({time.time() - t0:.0f} s)",
            flush=True,
        )
        if stale >= a.patience:
            print("  early stop")
            break
    print(f"best epoch {best_ep}: held-out criterion {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()

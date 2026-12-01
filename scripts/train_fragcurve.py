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
from train_fragapp_fast import build_cache, held_out, load_graphs, unpack  # noqa: E402

from casmi.chem import TEST_ADDUCTS  # noqa: E402
from casmi.models.ckpt import save_epoch  # noqa: E402
from casmi.models.fragapp import (  # noqa: E402
    N_INST,
    CurveAppearance,
    CurveCombAdductAppearance,
    CurveCombAppearance,
    CurveCombV2Appearance,
    adduct_onehot,
    pad_states,
    readout_adduct_dense,
    readout_comb_v2_dense,
    readout_curve_comb_dense,
    readout_curve_dense,
    remap_carrier_keys,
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
    ap.add_argument("--force-train", default="", help="parquet with ik14: never held out")
    ap.add_argument("--init", default="", help="start from this checkpoint's weights")
    ap.add_argument("--device", default="", help="cuda / cpu (default: cuda if available)")
    ap.add_argument(
        "--energy-dropout",
        type=float,
        default=0.0,
        help="share of training spectra shown with energy unknown (fresh draw each epoch)",
    )
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after the epoch past this")
    ap.add_argument("--quality", default="artifacts/spectrum_quality.parquet")
    ap.add_argument(
        "--neg-keep", type=float, default=1.0, help="cache: share of absent fragments kept"
    )
    ap.add_argument(
        "--comb-weight",
        type=float,
        default=0.0,
        help="> 0: second head for H-shift combs (clean pieces), loss weight",
    )
    ap.add_argument("--width", type=int, default=128, help="hidden width d of trunk and heads")
    ap.add_argument("--layers", type=int, default=4, help="message-passing layers")
    ap.add_argument(
        "--global-layers", type=int, default=0, help="Graphormer-style atom attention layers"
    )
    ap.add_argument(
        "--eval-train",
        type=int,
        default=3000,
        help="also score this many training molecules each epoch, as the held-out ones",
    )
    ap.add_argument(
        "--mol-weight",
        action="store_true",
        help="each molecule counts equally (spectra weighted 1/n of their molecule; user, "
        "2026-11-22: molecules with many adducts/energies must not dominate)",
    )
    ap.add_argument(
        "--curriculum",
        type=int,
        default=0,
        help="first N epochs only on the clean core: molecules with >= 1 clean peak and <= "
        "--core-atoms heavy atoms (user, 2026-11-22: learn the fundamentals first)",
    )
    ap.add_argument("--core-atoms", type=int, default=40)
    ap.add_argument(
        "--adducts",
        action="store_true",
        help="adduct input + carrier head (user, 2026-11-22); spectra of non-test adducts "
        "(dimers ...) are dropped",
    )
    ap.add_argument("--adduct-table", default="artifacts/spectrum_adduct.parquet")
    ap.add_argument("--carrier-weight", type=float, default=1.0, help="carrier head loss weight")
    ap.add_argument("--carrier-hidden", type=int, default=64, help="carrier head width (0: d)")
    ap.add_argument("--carrier-dropout", type=float, default=0.3)
    ap.add_argument(
        "--comb-v2",
        action="store_true",
        help="comb head v2 (adduct models): cut-atom attention, allowed H shifts only, smaller",
    )
    ap.add_argument("--comb-hidden", type=int, default=128)
    ap.add_argument(
        "--instruments", action="store_true", help="instrument family one-hot (adduct models)"
    )
    ap.add_argument(
        "--carrier-v2",
        action="store_true",
        help="carrier head attends over the fragment's N/O/S atoms (Na+ binding, OH/NH donors)",
    )
    ap.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    ap.add_argument("--comb-dropout", type=float, default=0.3)
    ap.add_argument(
        "--comb2",
        action="store_true",
        help="v6: the plain model (no adducts) with comb head v2 (and --instruments for the comb)",
    )
    ap.add_argument(
        "--freeze-curve",
        action="store_true",
        help="train only the comb head: trunk, curve head and 'other' slot frozen (from --init)",
    )
    ap.add_argument(
        "--carrier-only",
        action="store_true",
        help="train only the carrier head (everything else frozen, from --init) on molecules "
        "with carrier targets; early stop on the carrier's held-out BCE (28 Nov: adduct4's "
        "carrier head overfit after epoch 3)",
    )
    ap.add_argument(
        "--cat-weight",
        type=float,
        default=1.0,
        help="weight of Na+/K+/Cl- spectra in the curve loss (rare in training, ~1/4 of queries)",
    )
    ap.add_argument("--out", default="artifacts/models/fragcurve_v1/model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device {dev}", flush=True)

    def T(x):  # numpy -> tensor on the training device
        return torch.as_tensor(x).to(dev)

    ev = Path(a.events)
    if not (ev / "cache" / "rows.npz").exists():
        build_cache(ev, a.neg_keep)
    rz = dict(np.load(ev / "cache" / "rows.npz"))
    t_g = time.time()
    G, n_atoms, iks = load_graphs(ev / "cache" / "graphs.npz", dev)
    print(f"graphs loaded: {len(iks)} molecules, {time.time() - t_g:.0f} s", flush=True)
    mol, spec = rz["mol"], rz["row"]
    order = np.argsort(mol, kind="stable")
    bounds = np.searchsorted(mol[order], np.arange(len(iks) + 1))
    rows_of = [order[bounds[i] : bounds[i + 1]] for i in range(len(iks))]
    q = pd.read_parquet(a.quality)
    keep = q.usable.to_numpy()[spec]  # no low-precision or noise-dominated spectra
    if not a.all_energies:  # stepped-energy merges out: one unambiguous energy per spectrum
        keep &= q.ce_steps.to_numpy()[spec] <= 1
    ADDC = None
    GROUP = None  # adduct code per spectrum id, for the per-adduct report (-1: not a test adduct)
    if Path(a.adduct_table).exists():
        GROUP = pd.read_parquet(a.adduct_table).adduct.to_numpy(np.int8)
    if a.adducts:  # adduct code per row; non-test adducts (dimers, [M]+ ...) out
        add_np = pd.read_parquet(a.adduct_table).adduct.to_numpy(np.int8)[spec]
        print(f"adducts: {(add_np < 0).mean():.3f} of rows are not test adducts, dropped")
        keep &= add_np >= 0
        ADDC = T(np.maximum(add_np, 0).astype(np.int64))
    INSTC = None
    if a.instruments:  # instrument family code per row (casmi.models.fragapp.INST_CODE)
        inst_np = pd.read_parquet(a.adduct_table).inst.to_numpy(np.int8)[spec]
        INSTC = T(inst_np.astype(np.int64))
        print(
            "instrument families (rows):",
            dict(zip(*np.unique(inst_np, return_counts=True), strict=True)),
        )
    rows_of = [ix[keep[ix]] for ix in rows_of]
    CATW = None  # per spectrum id: --cat-weight for Na+/K+/Cl- spectra, else 1
    if a.cat_weight != 1.0 and GROUP is not None:
        CATW = np.where(np.isin(GROUP, [2, 3, 9]), a.cat_weight, 1.0)  # ADDUCT_CODE Na, K, Cl
        print(f"Na+/K+/Cl- spectra weighted {a.cat_weight:g} in the curve loss")
    print(
        f"quality filter (usable{'' if a.all_energies else ', single energy'}): "
        f"{keep.mean():.2f} of rows kept",
        flush=True,
    )
    test = np.array([held_out(str(ik)) for ik in iks])
    if a.force_train:  # these molecules always train (full-data model: validation structures)
        ft = set(pd.read_parquet(a.force_train).ik14)
        test &= ~np.isin(iks.astype(str), list(ft))
        print(f"--force-train: {np.isin(iks.astype(str), list(ft)).sum()} molecules always train")
    use = np.random.default_rng(1).random(len(iks)) < a.share
    tr_m, te_m = np.flatnonzero(~test & use), np.flatnonzero(test & use)
    X = rz["x"].astype(np.float64)
    KNOWN = np.isfinite(X) & (X > 0)
    LOGX = np.where(KNOWN, np.log(np.where(KNOWN, X, 1.0)), 0.0).astype(np.float32)
    SHARE, W, CTX = rz["share"], rz["weight"], T(rz["ctx"])
    print(
        f"{len(mol)} rows, {len(iks)} molecules; {len(tr_m)} train / {len(te_m)} held out; "
        f"energy known for {KNOWN.mean():.2f} of rows",
        flush=True,
    )
    use_comb = a.comb_weight > 0
    arch = {"d": a.width, "layers": a.layers}
    if a.global_layers:
        arch["global_layers"] = a.global_layers
    if a.adducts:
        arch = {**arch, "carrier_hidden": a.carrier_hidden, "carrier_dropout": a.carrier_dropout}
        if a.comb_v2:
            arch.update(comb_v2=True, comb_hidden=a.comb_hidden, comb_dropout=a.comb_dropout)
        if a.instruments:
            arch["instruments"] = True
        if a.carrier_v2:
            arch["carrier_v2"] = True
        net = CurveCombAdductAppearance(**arch).to(dev)
        arch = {**arch, "adducts": True}  # load_curve_net picks the class from this
    elif a.comb2:
        arch.update(comb_hidden=a.comb_hidden, comb_dropout=a.comb_dropout)
        if a.instruments:
            arch["instruments"] = True
        net = CurveCombV2Appearance(**arch).to(dev)
        arch = {**arch, "comb2": True}  # load_curve_net picks the class from this
    else:
        net = (CurveCombAppearance(**arch) if use_comb else CurveAppearance(**arch)).to(dev)
    print(
        f"model: width {a.width}, {a.layers} layers, "
        f"{sum(p_.numel() for p_ in net.parameters()):,} parameters",
        flush=True,
    )
    if a.init:
        st = remap_carrier_keys(torch.load(a.init, map_location=dev, weights_only=False)["state"])
        # heads of another shape (carrier, comb v2) start fresh
        own = net.state_dict()
        st = {k: v for k, v in st.items() if k not in own or own[k].shape == v.shape}
        missing, _ = net.load_state_dict(st, strict=False)  # loads onto net's device
        print(f"warm start from {a.init} (new: {sorted({k.split('.')[0] for k in missing})})")
    COMB = rz.get("comb")
    CAT = rz.get("cat", np.full(len(mol), np.nan, np.float32))
    if a.adducts:
        has_cat = np.isfinite(CAT)
        tr_rows_ = np.concatenate([rows_of[m] for m in tr_m])
        cat_mean = float(np.clip(CAT[tr_rows_[has_cat[tr_rows_]]].mean(), 1e-3, 1 - 1e-3))
        print(f"carrier targets on {has_cat.mean():.4f} of rows (mean kept {cat_mean:.3f})")
    if use_comb:
        has = np.isfinite(COMB).all(1)
        tr_rows = np.concatenate([rows_of[m] for m in tr_m])
        q_mean = COMB[tr_rows[has[tr_rows]]].mean(0)
        print(f"comb targets on {has.mean():.3f} of rows", flush=True)
    frozen = []
    if a.freeze_curve:  # only the comb head (comb, comb_q/k/v) learns
        assert a.init, "--freeze-curve needs --init"
        for name, p_ in net.named_parameters():
            if not name.startswith("comb"):
                p_.requires_grad_(False)
        frozen = [m for n_, m in net.named_children() if not n_.startswith("comb")]
        n_tr = sum(p_.numel() for p_ in net.parameters() if p_.requires_grad)
        print(f"frozen trunk + curve head: {n_tr:,} trainable parameters (comb head)")
    if a.carrier_only:
        assert a.init and a.adducts, "--carrier-only needs --init and --adducts"
        for name, p_ in net.named_parameters():
            if not name.startswith("carrier"):
                p_.requires_grad_(False)
        frozen = [m for n_, m in net.named_children() if not n_.startswith("carrier")]
        n_tr = sum(p_.numel() for p_ in net.parameters() if p_.requires_grad)
        tr_m = np.array([m for m in tr_m if has_cat[rows_of[m]].any()])
        print(f"carrier only: {n_tr:,} trainable parameters, {len(tr_m)} training molecules "
              "with carrier targets", flush=True)  # fmt: skip
    opt = torch.optim.AdamW(
        [p_ for p_ in net.parameters() if p_.requires_grad], lr=a.lr, weight_decay=a.wd
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    hide = {"spec": None}  # bool per spectrum id: energy shown as unknown (dropout, eval)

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
            frag = T(unpack(rz["bits"][ix], k))[None]
            ctx, logx, known = CTX[ix], LOGX[ix], KNOWN[ix]
            if hide["spec"] is not None:
                h_ = hide["spec"][spec[ix]]
                if h_.any():  # same encoding as a spectrum without energy (context())
                    ctx = ctx.clone()
                    ctx[T(h_), 3:5] = 0.0
                    logx, known = np.where(h_, 0.0, logx).astype(np.float32), known & ~h_
            if ADDC is not None:
                ctx = torch.cat([ctx, adduct_onehot(ADDC[ix])], 1)
            if INSTC is not None:
                ctx = torch.cat([ctx, torch.nn.functional.one_hot(INSTC[ix], N_INST).float()], 1)
            args = (
                net,
                hp[i : i + 1, :k],
                valid[i : i + 1, :k],
                G[m][3][None],
                frag,
                ctx[None],
                T(logx)[None],
                T(known)[None],
            )
            if ADDC is not None:
                ls, cl, car = readout_adduct_dense(*args, afeat=G[m][0][None])
                out.append((ix, ls[0], cl[0], car[0]))
            elif a.comb2:
                ls, cl = readout_comb_v2_dense(*args, afeat=G[m][0][None])
                out.append((ix, ls[0], cl[0], None))
            elif use_comb:
                ls, cl = readout_curve_comb_dense(*args)
                out.append((ix, ls[0], cl[0], None))
            else:
                out.append((ix, readout_curve_dense(*args)[0], None, None))
        return out

    def carrier_loss(ix, car):
        """BCE of the carrier head vs the observed share kept by the cation (sum, count)."""
        if car is None:
            return 0.0, 0
        j = np.flatnonzero(np.isfinite(CAT[ix]))
        if not len(j):
            return 0.0, 0
        t_ = T(CAT[ix[j]])
        return torch.nn.functional.binary_cross_entropy_with_logits(
            car[j], t_, reduction="sum"
        ), len(j)

    def comb_loss(ix, cl):
        """Cross-entropy of observed vs predicted H-shift shares on clean pieces (sum, count)."""
        if cl is None:
            return 0.0, 0
        j = np.flatnonzero(has[ix])
        if not len(j):
            return 0.0, 0
        q = T(COMB[ix[j]])
        lj = cl[j]
        ok = (
            lj > -1e3
        )  # comb v2: impossible shifts are masked; the target renormalised over the rest
        q = q * ok
        keep = q.sum(-1) > 0
        q = q[keep] / q[keep].sum(-1, keepdim=True)
        return -(q * torch.log_softmax(lj[keep], -1)).sum(), int(keep.sum())

    def spectrum_loss(ix, ls, per_spectrum: bool = False, spec_w=None):
        """Shared-budget cross-entropy, summed over the molecule's spectra; and their count
        (``per_spectrum``: also the spectrum ids and their own cross-entropies; ``spec_w``: weight
        per spectrum id: the weighted sum over the plain count)."""
        sp = spec[ix]
        u, inv = np.unique(sp, return_inverse=True)
        inv_t = T(inv)
        w = T(W[ix])
        s_obs = T(SHARE[ix]).double()
        lw = ls.double() + torch.log(w.double())  # weighted (sampled negatives stand for many)
        mx = torch.full((len(u),), -1e9, dtype=torch.float64, device=dev).scatter_reduce(
            0, inv_t, lw, reduce="amax"
        )
        mx = torch.maximum(mx, net.other.double().detach())
        z = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(
            0, inv_t, torch.exp(lw - mx[inv_t])
        )
        z = z + torch.exp(net.other.double() - mx)
        logz = torch.log(z) + mx
        tot_obs = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(0, inv_t, s_obs)
        other_obs = (1 - tot_obs).clamp(min=0)
        per = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(
            0, inv_t, -(s_obs * (ls.double() - logz[inv_t]))
        ) - other_obs * (net.other.double() - logz)
        if per_spectrum:
            return per.sum(), len(u), u, per.detach().cpu().numpy()
        if spec_w is not None:
            # weighted sum over the plain count: a molecule with only Na+ spectra weighs more too
            return (per * T(spec_w[u]).double()).sum(), len(u)
        return per.sum(), len(u)

    def predicted_shares(ix, ls):
        """Predicted intensity share of every row in its spectrum (shared budget, weights)."""
        sp = spec[ix]
        lsn = ls.detach().cpu().numpy().astype(float)
        lw = lsn + np.log(W[ix])
        out = np.zeros(len(ix))
        oth = float(net.other)
        for s_ in np.unique(sp):
            j = np.flatnonzero(sp == s_)
            m = max(lw[j].max(), oth)
            z = np.exp(lw[j] - m).sum() + np.exp(oth - m)
            out[j] = np.exp(lsn[j] - m) / z
        return out

    def frag_energy_pairs(ix, ls, pairs, curves):
        """Per fragment of one molecule seen in spectra at different known energies (user,
        2026-11-21): pairs (energy ratio, observed share change, predicted share change) and,
        with >= 3 energies, (observed shares, predicted shares) along energy."""
        p = predicted_shares(ix, ls)
        known = KNOWN[ix]
        key = [tuple(b) for b in rz["bits"][ix]]
        groups: dict = {}
        for r_, k_ in enumerate(key):
            if known[r_]:
                groups.setdefault(k_, []).append(r_)
        for rows in groups.values():
            if len(rows) < 2:
                continue
            rows = sorted(rows, key=lambda r_: X[ix][r_])
            e = X[ix][rows]
            so, sp_ = SHARE[ix][rows], p[rows]
            if so.max() <= 0:  # never observed: nothing to learn about its curve
                continue
            for i1 in range(len(rows)):
                for i2 in range(i1 + 1, len(rows)):
                    if e[i2] > 1.15 * e[i1]:
                        pairs.append((e[i2] / e[i1], so[i2] - so[i1], sp_[i2] - sp_[i1]))
            if len(np.unique(np.round(e, 3))) >= 3:
                curves.append((so, sp_))

    def energy_report(pairs, curves):
        """Direction agreement of per-fragment share changes, by energy ratio; and per-fragment
        rank correlation of observed vs predicted share along energy."""
        out = {}
        if pairs:
            P = np.array(pairs)
            big = np.abs(P[:, 1]) >= 0.01  # observed change of at least 1 % of the spectrum
            for lo, hi, name in ((1.15, 2, "<2x"), (2, 3, "2-3x"), (3, 1e9, ">3x")):
                m = big & (P[:, 0] >= lo) & (P[:, 0] < hi)
                if m.sum():
                    out[name] = (float((np.sign(P[m, 1]) == np.sign(P[m, 2])).mean()), int(m.sum()))
        if curves:
            from scipy.stats import spearmanr

            ok = [(a_, b_) for a_, b_ in curves if np.std(a_) > 0 and np.std(b_) > 0]
            rho = np.array([spearmanr(a_, b_).statistic for a_, b_ in ok])
            npts = np.array([len(a_) for a_, _ in ok])
            out["rho"] = (float(np.nanmedian(rho)), len(rho))  # lattice-valued: 3 points -> +-0.5/1
            out["rho_mean"] = float(np.nanmean(rho))
            out["rho_by_n"] = {  # mean rho by number of energies along the curve
                k: (float(np.nanmean(rho[sel])), int(sel.sum()))
                for k, sel in (
                    ("3", npts == 3),
                    ("4-5", (npts >= 4) & (npts <= 5)),
                    ("6+", npts >= 6),
                )
                if sel.any()
            }
            # pooled pairs: share of energy pairs whose observed and predicted order agree
            agree = tot = 0
            for a_, b_ in ok:
                da, db = np.subtract.outer(a_, a_), np.subtract.outer(b_, b_)
                iu = np.triu_indices(len(a_), 1)
                m = da[iu] != 0
                agree += int((np.sign(da[iu][m]) == np.sign(db[iu][m])).sum())
                tot += int(m.sum())
            out["pairs_concordant"] = (agree / max(tot, 1), tot)
        return out

    def hidden_energy_ce(mols):
        """Held-out curve CE with every energy hidden (how spectra without energy fare)."""
        net.eval()
        hide["spec"] = np.ones(n_spec, bool)
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in range(0, len(mols), 16):
                for ix, ls, _, _ in molecule_logs(mols[b : b + 16]):
                    ce, k = spectrum_loss(ix, ls)
                    tot += float(ce)
                    n += k
        hide["spec"] = None
        return tot / max(n, 1)

    def evaluate(mols):
        net.eval()
        tot, n = 0.0, 0
        comb_tot, comb_n, comb_base = 0.0, 0, 0.0
        car_tot, car_n, car_base = 0.0, 0, 0.0
        by_add: dict[int, list] = {}
        pairs, curves = [], []
        with torch.no_grad():
            for b in range(0, len(mols), 16):
                for ix, ls, cl, car in molecule_logs(mols[b : b + 16]):
                    if GROUP is not None:
                        _, _, u_, per_ = spectrum_loss(ix, ls, per_spectrum=True)
                        for c_, v_ in zip(GROUP[u_], per_, strict=True):
                            by_add.setdefault(int(c_), []).append(float(v_))
                    cr, kr = carrier_loss(ix, car)
                    if kr:
                        car_tot += float(cr)
                        car_n += kr
                        t_ = CAT[ix][np.isfinite(CAT[ix])]
                        car_base += float(
                            -(t_ * np.log(cat_mean) + (1 - t_) * np.log(1 - cat_mean)).sum()
                        )
                    ce, k = spectrum_loss(ix, ls)
                    tot += float(ce)
                    n += k
                    cc, kc = comb_loss(ix, cl)
                    comb_tot += float(cc)
                    comb_n += kc
                    if kc:
                        q = COMB[ix[has[ix]]]
                        comb_base += float(-(q * np.log(q_mean)).sum())
                    frag_energy_pairs(ix, ls, pairs, curves)
        comb = (comb_tot / comb_n, comb_base / comb_n) if comb_n else (np.nan, np.nan)
        er = energy_report(pairs, curves)
        if by_add:
            er["by_adduct"] = {c_: (float(np.mean(v_)), len(v_)) for c_, v_ in by_add.items()}
        if car_n:
            er["carrier"] = (car_tot / car_n, car_base / car_n, car_n)
        return tot / max(n, 1), er, comb

    rng = np.random.default_rng(0)
    n_spec = int(spec.max()) + 1
    te_hide = te_m[np.random.default_rng(2).random(len(te_m)) < 0.2]  # subset: one more pass
    # training molecules scored exactly like the held-out ones: an honest train/held-out gap
    tr_eval = np.random.default_rng(3).permutation(tr_m)[: a.eval_train]
    t_start = time.time()
    if a.curriculum:
        clean = np.array([bool(np.isfinite(COMB[ix]).all(1).any()) for ix in rows_of])
        core_m = tr_m[clean[tr_m] & (n_atoms[tr_m] <= a.core_atoms)]
        print(
            f"curriculum: first {a.curriculum} epochs on the clean core, {len(core_m)} of "
            f"{len(tr_m)} training molecules",
            flush=True,
        )
    best, best_ep, stale = np.inf, 0, 0
    head_best = {"curve": (np.inf, 0), "comb": (np.inf, 0), "carrier": (np.inf, 0)}
    head_stale = {"curve": 0, "comb": 0, "carrier": 0}  # per head: epochs past its best
    for ep in range(a.epochs):
        net.train()
        for m_ in frozen:  # no dropout noise in the frozen trunk / curve head
            m_.eval()
        perm = rng.permutation(core_m if ep < a.curriculum else tr_m)
        tot, n, t0 = 0.0, 0, time.time()
        hide["spec"] = rng.random(n_spec) < a.energy_dropout if a.energy_dropout > 0 else None
        for b in range(0, len(perm), a.mols):
            loss, k, closs, ck = 0.0, 0, 0.0, 0
            rloss, rk = 0.0, 0
            batch = molecule_logs(perm[b : b + a.mols])
            for ix, ls, cl, car in batch:
                ce, kk = spectrum_loss(ix, ls, spec_w=CATW)  # CATW: Na+/K+/Cl- spectra upweighted
                cc, kc = comb_loss(ix, cl)
                cr, kr = carrier_loss(ix, car)
                if kr:  # per-molecule mean (molecules with many cation spectra do not dominate)
                    rloss = rloss + cr / kr
                    rk += 1
                if a.mol_weight:  # per-molecule means, then the mean over molecules
                    loss = loss + ce / max(kk, 1)
                    if kc:
                        closs = closs + cc / kc
                        ck += 1
                    k += 1
                else:
                    loss = loss + ce
                    closs = closs + cc
                    k += kk
                    ck += kc
            loss = loss / max(k, 1)
            if ck:
                loss = loss + a.comb_weight * closs / ck
            if rk:
                loss = loss + a.carrier_weight * rloss / rk
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * k
            n += k
        sched.step()
        hide["spec"] = None
        ce, er, (cce, cbase) = evaluate(te_m)
        tr_ce, _, (tr_cce, _) = evaluate(tr_eval) if len(tr_eval) else (np.nan, {}, (np.nan, 0))
        ce_hidden = hidden_energy_ce(te_hide)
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
            {
                "ce": ce,
                "comb_ce": cce,
                "energy": er,
                "ce_energy_hidden": ce_hidden,
                "train_ce": tr_ce,
                "train_comb_ce": tr_cce,
            },
            best=bool(mark),
            arch=arch,
        )
        car_v = er["carrier"][0] if "carrier" in er else np.nan
        for head, v in (("curve", ce), ("comb", cce if use_comb else np.nan), ("carrier", car_v)):
            if np.isfinite(v) and v < head_best[head][0] - 1e-5:
                head_best[head], head_stale[head] = (v, ep + 1), 0
                torch.save(
                    {
                        "state": net.state_dict(),
                        "epoch": ep + 1,
                        "metrics": {"ce": ce, "comb_ce": cce},
                        "arch": arch,
                    },
                    Path(a.out).with_name(f"{Path(a.out).stem}_best_{head}.pt"),
                )
            else:
                head_stale[head] += 1
        dirs = "  ".join(
            f"{k} {v[0]:.2f} (n={v[1]})" for k, v in er.items() if k in ("<2x", "2-3x", ">3x")
        )
        by_n = "  ".join(
            f"{k} pts {v[0]:.3f} (n={v[1]})" for k, v in er.get("rho_by_n", {}).items()
        )
        pc = er.get("pairs_concordant", (np.nan, 0))
        rho = er.get("rho", (np.nan, 0))
        print(
            f"  epoch {ep + 1}: train {tot / max(n, 1):.4f}  held-out curve CE {ce:.4f}{mark}"
            + (f"  comb CE {cce:.4f} (constant {cbase:.4f})" if use_comb else "")
            + f"\n    training molecules scored the same way ({len(tr_eval)}): curve CE "
            f"{tr_ce:.4f}, comb CE {tr_cce:.4f}  (gap to held-out: {ce - tr_ce:+.4f}, "
            f"{cce - tr_cce:+.4f})"
            + (
                f"\n    carrier head (share kept by Na+/K+/Cl-), held-out BCE "
                f"{er['carrier'][0]:.4f} (constant {er['carrier'][1]:.4f}, n={er['carrier'][2]})"
                if "carrier" in er
                else ""
            )
            + (
                "\n    held-out curve CE by adduct: "
                + "  ".join(
                    f"{TEST_ADDUCTS[c_] if c_ >= 0 else 'other'} {v_[0]:.3f} (n={v_[1]})"
                    for c_, v_ in sorted(er["by_adduct"].items(), key=lambda kv: -kv[1][1])
                )
                if "by_adduct" in er
                else ""
            )
            + f"\n    held-out curve CE with energy hidden: {ce_hidden:.4f}"
            f" ({len(te_hide)} molecules)"
            + f"\n    per fragment, share change with energy, same direction: {dirs}"
            + f"\n    per fragment, rank correlation along energy (>= 3 energies): "
            f"median {rho[0]:.2f}, mean {er.get('rho_mean', np.nan):.3f} (n={rho[1]}); "
            f"mean by curve length: {by_n}"
            f"\n    energy pairs in the same order (observed vs predicted): {pc[0]:.3f} "
            f"(n={pc[1]})  ({time.time() - t0:.0f} s)",
            flush=True,
        )
        heads = ("curve", "comb") if use_comb else ("curve",)
        heads = heads + (("carrier",) if a.adducts else ())
        if a.carrier_only:
            heads = ("carrier",)
        if all(head_stale[h] >= a.patience for h in heads):  # every head past its best
            print("  early stop")
            break
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print(f"  time limit ({a.max_minutes:.0f} min) reached")
            break
    print(f"best epoch {best_ep}: held-out criterion {best:.4f} -> {a.out}")
    for h, (v, e) in head_best.items():
        if e:
            print(f"best {h} head: epoch {e}, held-out {v:.4f}")


if __name__ == "__main__":
    main()

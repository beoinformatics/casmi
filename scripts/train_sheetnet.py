"""Train SheetNet (casmi/models/sheetnet.py): spectrum matrix -> answer sheet, listwise over the
true structure and its hard negatives (same mass window, sheet available).

Batches come from the contrastive sampler in set mode (k spectra of one structure; family-level
exclusion of validation relatives via struct_meta / exclude_val_sim as the peakatom recipe).
Loss = cross-entropy of the true structure among {true, hard negatives} under the candidate
log-likelihood-ratio score + bce_w * binary cross-entropy of the true structure's cells over
the group's cell union. Monitoring: top-1 and MRR among the hard negatives on held-out
structures. Checkpoints: <out> (best held-out MRR) and <out stem>_last.pt (every eval).

    python scripts/train_sheetnet.py --out artifacts/models/sheetnet_v0/model.pt \
        --steps 3000 --batch 32 --n-hard 8 --set-k 4 --workers 4 --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F  # noqa: N812

from casmi.candidates.library import SpectralLibrary
from casmi.models import ckpt
from casmi.models.data import BatchStream, ContrastiveSampler, SamplerConfig, tanimoto_packed
from casmi.models.sheetnet import (
    SheetNet,
    SheetNetConfig,
    SheetStore,
    candidate_scores,
    group_cells,
)


class SheetSampler(ContrastiveSampler):
    """Set batches that also carry the true structure's and the hard negatives' sheet indices;
    hard negatives are drawn only among window structures that have a sheet."""

    sheet_of: np.ndarray  # (N_db,) sheet index or -1

    same_formula: float = 0.0  # share of hard negatives drawn among same-formula structures (v2)
    formula_code: np.ndarray  # (N_db,) factorized formula
    near_frac: float = 0.0  # share of the same-formula negatives taken as the most similar isomers

    def _hard_negatives(self, pos: np.ndarray) -> np.ndarray:
        k = self.cfg.n_hard
        out = np.empty((len(pos), k), np.int64)
        for i, s in enumerate(pos):
            lo, hi = self.win_lo[s], self.win_hi[s]
            cand = np.arange(lo, hi)
            cand = cand[(cand != s) & (self.sheet_of[cand] >= 0)]
            iso = cand[self.formula_code[cand] == self.formula_code[s]] if self.same_formula > 0 else cand[:0]
            k_iso = min(len(iso), int(round(k * self.same_formula)))
            k_near = min(k_iso, int(round(k_iso * self.near_frac)))
            if k_near and len(iso) > k_near:  # the most similar isomers (look-alikes), rest random
                sims = tanimoto_packed(np.asarray(self.fp[s]), np.asarray(self.fp[iso]))
                sims[sims >= 0.999] = -1.0  # identical fingerprints cannot be told apart
                near = iso[np.argsort(-sims, kind="stable")[:k_near]]
                rest_iso = np.setdiff1d(iso, near, assume_unique=True)
                pick = np.concatenate([near, self.rng.choice(rest_iso, size=k_iso - k_near, replace=False)])
            else:
                pick = self.rng.choice(iso, size=k_iso, replace=False) if k_iso else iso[:0]
            rest = np.setdiff1d(cand, pick, assume_unique=True)
            k_rest = min(len(rest), k - k_iso)
            pick = np.concatenate([pick, self.rng.choice(rest, size=k_rest, replace=False)])
            if len(pick) < k:
                pad = self.rng.choice(self.with_sheet, size=k - len(pick), replace=False)
                pick = np.concatenate([pick, pad])
            out[i] = pick
        return out

    min_peaks: int = 0  # set draws prefer spectra with >= min_peaks peaks (v1 filter)
    npeaks: np.ndarray

    def _pick_set(self, s: int) -> np.ndarray:
        cfg = self.cfg
        members = self.order[self.start[s] : self.start[s] + self.counts[s]]
        if self.min_peaks > 0:
            good = members[self.npeaks[self.rows[members]] >= self.min_peaks]
            if len(good):
                members = good
        if len(members) == 1 or self.rng.random() < cfg.set_p1:
            return members[self.rng.integers(len(members)) :][:1]
        if self.rng.random() < cfg.set_same_inst:
            inst = self.inst[members]
            same = members[inst == inst[self.rng.integers(len(members))]]
            if len(same) >= 2:
                members = same
        k = int(self.rng.integers(2, min(cfg.set_k, len(members)) + 1))
        return self.rng.choice(members, size=k, replace=False)

    def batch_set(self, holdout: bool = False) -> dict:
        cfg = self.cfg
        pool = self.hold_s if holdout else self.train_s
        n = min(cfg.batch_size, len(pool))
        s = self.rng.choice(pool, size=n, replace=False, p=None if holdout else self.p_train)
        picks = [self._pick_set(int(x)) for x in s]
        flat = np.concatenate(picks)
        sb = self._spectrum_batch(flat, augment=not holdout)
        kmax, p = cfg.set_k, cfg.max_peaks
        out = {
            "peaks": np.zeros((n, kmax, p, 2), np.float32),
            "mask": np.zeros((n, kmax, p), bool),
            "smask": np.zeros((n, kmax), bool),
            "adduct": np.zeros((n, kmax), np.int64),
            "mode": np.zeros((n, kmax), np.int64),
            "instrument": np.zeros((n, kmax), np.int64),
            "ce": np.full((n, kmax), -1.0, np.float32),
            "precursor_mz": np.zeros((n, kmax), np.float32),
        }
        j = 0
        for i, pk in enumerate(picks):
            m = len(pk)
            for key in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz"):
                out[key][i, :m] = sb[key][j : j + m]
            out["smask"][i, :m] = True
            j += m
        pos = self.struct[[pk[0] for pk in picks]]
        neg = self._hard_negatives(pos)
        out["row"] = self.rows[[pk[0] for pk in picks]]  # library row of each example's first spectrum
        out["pos_sheet"] = self.sheet_of[pos]
        out["neg_sheet"] = self.sheet_of[neg]
        return out


def make_sampler(args, store: SheetStore) -> SheetSampler:
    lib = SpectralLibrary(args.library)
    fp = np.load(args.fp, mmap_mode="r")
    cfg = SamplerConfig(
        batch_size=args.batch, n_hard=args.n_hard, max_peaks=args.max_peaks,
        struct_meta=args.struct_meta, exclude_val_sim=args.exclude_val_sim,
        holdout_by_family=bool(args.struct_meta), set_k=args.set_k, set_p1=args.set_p1,
        peak_dropout=args.peak_dropout, int_jitter=args.int_jitter, seed=args.seed,
    )  # fmt: skip
    smp = SheetSampler(lib, fp, args.index, cfg)
    smp.min_peaks, smp.npeaks = args.min_peaks, lib.n
    ik = pq.read_table(args.db, columns=["ik14"]).column("ik14").to_numpy(zero_copy_only=False)
    smp.sheet_of = np.array([store.index.get(k, -1) for k in ik], dtype=np.int64)
    smp.with_sheet = np.flatnonzero(smp.sheet_of >= 0)
    smp.same_formula = args.same_formula
    smp.near_frac = args.near_frac
    if args.same_formula > 0:
        import pandas as pd

        fml = (
            pq.read_table(args.db, columns=["formula"])
            .column("formula")
            .to_numpy(zero_copy_only=False)
        )
        smp.formula_code = pd.factorize(fml)[0].astype(np.int64)
        if args.isomers_only:  # examples need >= 1 same-formula rival with a sheet in the window
            has_iso = np.zeros(len(smp.u), bool)
            for j, st in enumerate(smp.u):
                c = np.arange(smp.win_lo[st], smp.win_hi[st])
                c = c[(c != st) & (smp.sheet_of[c] >= 0)]
                has_iso[j] = int((smp.formula_code[c] == smp.formula_code[st]).sum()) >= max(1, args.iso_min)
            smp.train_s = smp.train_s[has_iso[smp.train_s]]
            smp.hold_s = smp.hold_s[has_iso[smp.hold_s]]
            print(
                f"isomers only: train {len(smp.train_s):,}, holdout {len(smp.hold_s):,}", flush=True
            )
    # training structures without a sheet cannot be examples
    has = smp.sheet_of[smp.u] >= 0
    smp.train_s = smp.train_s[has[smp.train_s]]
    smp.hold_s = smp.hold_s[has[smp.hold_s]]
    if args.holdout_tan > 0:  # honest monitor: no training structure near a holdout structure
        _tanimoto_holdout(smp, args)
    # sampling weights (enveda-180-only down-weighting) re-normalised over the kept train set
    w = smp.w_u[smp.train_s]
    if args.np_weight > 0:  # natural-product-like structures sampled more often
        nps = pd.read_parquet(args.np_score).groupby("ik14").np_score.mean()  # one score per key
        ik = pq.read_table(args.db, columns=["ik14"]).column("ik14").to_numpy()[smp.u[smp.train_s]]
        sc = np.nan_to_num(nps.reindex(ik).to_numpy(float), nan=0.0).clip(-3.0, 4.0)
        hi = sc > 1.0
        before = w[hi].sum() / w.sum()
        w = w * np.exp(args.np_weight * sc)
        print(f"np-weight {args.np_weight}: NP-like (score > 1) share of sampling mass "
              f"{before:.1%} -> {w[hi].sum() / w.sum():.1%} ({hi.mean():.1%} of structures)", flush=True)  # fmt: skip
    smp.p_train = w / w.sum()
    print(f"sampler: train structures {len(smp.train_s):,}, holdout {len(smp.hold_s):,}, "
          f"excluded (validation relatives) {smp.n_excluded:,}; DB rows with a sheet "
          f"{len(smp.with_sheet):,}; dropped structures without a sheet {int((~has).sum()):,}",
          flush=True)  # fmt: skip
    return smp


def _tanimoto_holdout(smp, args) -> None:
    """Monitoring holdout like the validation rule: ``holdout_n`` random structures, and every
    training structure with Morgan-2 Tanimoto >= ``holdout_tan`` to any of them is dropped."""
    rng = np.random.default_rng(args.seed + 1)
    allv = np.union1d(smp.train_s, smp.hold_s)
    hold = np.sort(rng.choice(allv, size=min(args.holdout_n, len(allv)), replace=False))
    fp = np.load(args.fp, mmap_mode="r")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    bits = lambda rows: torch.as_tensor(np.unpackbits(np.asarray(fp[smp.u[rows]]), axis=1),  # noqa: E731
                                        device=dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)  # fmt: skip

    def near_to(rows, ref):
        h = bits(ref)
        hn = h.sum(1)
        near = np.zeros(len(rows), bool)
        for a in range(0, len(rows), 20000):
            t = bits(rows[a : a + 20000])
            inter = (t @ h.T).float()
            tan = inter / (t.sum(1, keepdim=True).float() + hn[None].float() - inter).clamp(min=1)
            near[a : a + 20000] = (tan >= args.holdout_tan).any(1).cpu().numpy()
        return near

    if getattr(args, "holdout_family", False):  # whole families: seeds + their relatives are held out
        rest = np.setdiff1d(allv, hold)
        hold = np.union1d(hold, rest[near_to(rest, hold)])
    train = np.setdiff1d(allv, hold)
    near = near_to(train, hold)
    smp.train_s, smp.hold_s = train[~near], hold
    print(f"Tanimoto holdout{' (families)' if getattr(args, 'holdout_family', False) else ''}: {len(hold):,} structures; dropped {int(near.sum()):,} training "
          f"structures at Tanimoto >= {args.holdout_tan}", flush=True)  # fmt: skip


def to_device(b: dict, device) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in b.items()
            if k not in ("pos_sheet", "neg_sheet", "row")}  # fmt: skip


def _rss_gb() -> float:
    """Resident memory of this process and its children (data workers), GB."""
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    try:
        with open("/sys/fs/cgroup/memory.current") as f:  # the container's total, when visible
            return int(f.read()) / 2**30
    except OSError:
        return r / 2**20


def step_loss(net, store, b, device, bce_w: float, max_cells: int):
    h = net.summarise(to_device(b, device))
    groups = [[int(p), *map(int, ng)] for p, ng in zip(b["pos_sheet"], b["neg_sheet"], strict=True)]
    if getattr(net, "molecule_aware", False):  # v3: each candidate scored on its own cells
        from casmi.models.sheetnet3 import candidate_scores3

        scores = candidate_scores3(net, h, store, groups, device)
        gc = {"ex": np.array([len(groups) - 1]), "n": 0}
    else:
        gc = group_cells(store, groups, max_cells=max_cells)
        scores = candidate_scores(net, h, store, gc, device)
    s = torch.stack(scores)  # (B, 1 + n_hard), true at 0
    target = torch.zeros(len(s), dtype=torch.long, device=device)
    loss_list = F.cross_entropy(s, target)
    al = getattr(net, "_annot_loss", None)
    if al is not None and net.training:  # Tally v2 fragment-annotation auxiliary loss
        loss_list = loss_list + getattr(net, "annot_w", 0.0) * al
        net._annot_loss = None
    # auxiliary: the true structure's cells over the union (same logits, recomputed cheaply)
    rank = (s[:, 1:] >= s[:, :1]).sum(1)  # ties count against the true structure
    top1 = (rank == 0).float().mean()
    mrr = (1.0 / (rank + 1).float()).mean()
    return loss_list, top1, mrr, int(gc["ex"].max() + 1), len(gc["ex"])


def _mine(net, store, b, device, args) -> dict:
    """Keep ``n_hard`` of the pool's negatives: the ``mine_frac`` the current model scores highest
    (its own confusions) plus a random rest (guards against mislabelled look-alikes)."""
    from casmi.models.sheetnet3 import candidate_scores3

    k = args.n_hard
    k_m = int(round(k * args.mine_frac))
    was_training = net.training
    net.eval()
    with torch.no_grad():
        h = net.summarise(to_device(b, device))
        groups = [[int(p), *map(int, ng)] for p, ng in zip(b["pos_sheet"], b["neg_sheet"], strict=True)]
        s = torch.stack(candidate_scores3(net, h, store, groups, device))[:, 1:].float().cpu().numpy()
    net._annot_loss = None
    net.train(was_training)
    rng = np.random.default_rng()
    keep = np.empty((len(s), k), np.int64)
    for i, row in enumerate(s):
        if args.mine_temp > 0:  # Gumbel top-k = sampling without replacement by softmax(score / T)
            g = row / args.mine_temp + rng.gumbel(size=len(row))
            order = np.argsort(-g, kind="stable")
        else:
            order = np.argsort(-row, kind="stable")
        top = order[:k_m]
        rest = rng.choice(order[k_m:], size=k - k_m, replace=False)
        keep[i] = np.concatenate([top, rest])
    b = dict(b)
    b["neg_sheet"] = np.take_along_axis(b["neg_sheet"], keep, axis=1)
    return b


def _val_batches(smp, args, split: str) -> list[dict]:
    """Validation answers of ``split`` scored like the monitor: the first library spectrum of each
    gate query (build/query_rows_paired.parquet), trainer-style same-formula negatives from the
    sampler, timsTOF / energy unknown (the gate's inputs). Batches of ``args.batch``."""
    from casmi.models import featurize as feat

    t = pd.read_parquet("build/query_rows_paired.parquet")
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet", columns=["qid", "ik14", "is_answer", "split"])
    w = w[w.is_answer & (w.split == split)].drop_duplicates("qid").set_index("qid")
    db_ik = pq.read_table(args.db, columns=["ik14"]).column("ik14").to_numpy(zero_copy_only=False)
    row_of_ik = {str(k): r for r, k in enumerate(db_ik)}
    lib, p = smp.lib, args.max_peaks
    ex = []
    for q, rows, ads in zip(t.qid, t.rows, t.adducts, strict=True):
        if q not in w.index:
            continue
        st = row_of_ik.get(str(w.ik14[q]))
        if st is None or smp.sheet_of[st] < 0:
            continue
        c = np.arange(smp.win_lo[st], smp.win_hi[st])
        c = c[(c != st) & (smp.sheet_of[c] >= 0)]
        if int((smp.formula_code[c] == smp.formula_code[st]).sum()) < args.n_hard:
            continue
        r0 = int(rows[0])
        mz, it = lib.spectrum(r0)
        if len(mz) > p:
            keep = np.sort(np.argpartition(-it, p - 1)[:p])
            mz, it = mz[keep], it[keep]
        ex.append((st, mz, it, str(ads[0]), float(lib.meta.precursor_mz.iat[r0])))
    out = []
    for a in range(0, len(ex), args.batch):
        chunk = ex[a : a + args.batch]
        n = len(chunk)
        b = {"peaks": np.zeros((n, 1, p, 2), np.float32), "mask": np.zeros((n, 1, p), bool),
             "smask": np.ones((n, 1), bool), "adduct": np.zeros((n, 1), np.int64),
             "mode": np.zeros((n, 1), np.int64),
             "instrument": np.full((n, 1), feat.INSTRUMENTS.index("timstof"), np.int64),
             "ce": np.full((n, 1), -1.0, np.float32), "precursor_mz": np.zeros((n, 1), np.float32)}  # fmt: skip
        for i, (_st, mz, it, ad, prec) in enumerate(chunk):
            k = len(mz)
            b["peaks"][i, 0, :k, 0], b["peaks"][i, 0, :k, 1], b["mask"][i, 0, :k] = mz, it, True
            b["adduct"][i, 0] = feat.ADDUCT_INDEX.get(ad, feat.ADDUCT_INDEX["other"])
            b["mode"][i, 0] = int(ad.endswith("-"))
            b["precursor_mz"][i, 0] = prec
        pos = np.array([x[0] for x in chunk])
        b["pos_sheet"] = smp.sheet_of[pos]
        b["neg_sheet"] = smp.sheet_of[smp._hard_negatives(pos)]
        out.append(b)
    print(f"{split} monitor: {len(ex)} answers with a sheet and >= {args.n_hard} isomers", flush=True)
    return out


_SPEC_KEYS = ("peaks", "mask", "smask", "adduct", "mode", "instrument", "ce", "precursor_mz")


def _blank(b: dict) -> dict:
    """Control: no fragment peaks (only the precursor token remains)."""
    return {**b, "mask": np.zeros_like(b["mask"])}


def _shuffled(b: dict) -> dict:
    """Control: each structure group gets another example's spectra (rolled by one)."""
    return {**b, **{k: np.roll(b[k], 1, axis=0) for k in _SPEC_KEYS}}


def _gate(net, opt, step: int, cfg, args) -> None:
    """Paired gate vs Dcut on the validation queries (relatives excluded from training) for a
    snapshot <out stem>_gate<step>.pt; the summary goes into the training log."""
    import subprocess
    import sys

    p = Path(args.out)
    snap = p.with_name(f"{p.stem}_gate{step}{p.suffix}")
    snap.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "epoch": step, "cfg": cfg.to_dict(), "args": vars(args)}, snap)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for dev in dict.fromkeys([args.device, "cpu"]):  # GPU first; CPU if it runs out of memory
        r = subprocess.run([sys.executable, "scripts/eval_sheetnet_paired.py", "--model", str(snap),
                            "--sheets", args.sheets, "--device", dev, "--query-rows",
                            "build/query_rows_paired.parquet",
                            "--out", str(snap.with_suffix(".parquet")),
                            "--save-scores", str(snap.with_name(snap.stem + "_scores.parquet"))],
                           capture_output=True, text=True)  # fmt: skip
        lines = [x for x in r.stdout.splitlines() if "| Dcut" in x]
        if lines:
            break
    print(f"  GATE step {step}:" + ("\n    " + "\n    ".join(lines) if lines else f" failed: {r.stderr[-400:]}"),
          flush=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheets", default="artifacts/sheets")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--index", default="artifacts/train/index.npz")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--fp", default="artifacts/db/fp_morgan2_2048.npy")
    ap.add_argument("--struct-meta", default="artifacts/train/struct_meta_pool.parquet")
    ap.add_argument("--exclude-val-sim", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-hard", type=int, default=8)
    ap.add_argument("--set-k", type=int, default=4)
    ap.add_argument("--set-p1", type=float, default=0.25)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--max-cells", type=int, default=6000)
    ap.add_argument("--peak-dropout", type=float, default=0.1)
    ap.add_argument("--int-jitter", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bce-w", type=float, default=0.0)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--gnn-layers", type=int, default=4)
    ap.add_argument("--judge-hidden", type=int, default=0, help="0 = d")
    ap.add_argument("--cross-dim", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--warm-gnn", default="artifacts/models/peakatom_Dcut_d2_np8/model.pt")
    ap.add_argument(
        "--same-formula", type=float, default=0.0, help="share of same-formula negatives"
    )
    ap.add_argument("--isomers-only", action="store_true", help="train on structures with isomers")
    ap.add_argument(
        "--min-peaks", type=int, default=0, help="prefer spectra with >= this many peaks"
    )
    ap.add_argument("--resume", default="")
    ap.add_argument("--iso-min", type=int, default=1, help="with --isomers-only: minimum same-formula rivals")
    ap.add_argument("--holdout-tan", type=float, default=0.0, help="Tanimoto holdout threshold (0 = scaffold families)")
    ap.add_argument("--holdout-n", type=int, default=1500)
    ap.add_argument("--holdout-family", action="store_true",
                    help="holdout = seeds + their relatives (Tanimoto >= holdout-tan); training drops a second ring")
    ap.add_argument("--mol-dropout", type=float, default=0.0)
    ap.add_argument("--near-frac", type=float, default=0.0, help="share of same-formula negatives = most similar isomers")
    ap.add_argument("--energy-judge", action="store_true", help="Tally v2: CE + log w to the judge")
    ap.add_argument("--step-k", default="", help="Tally v2: step comb H shifts, e.g. -1,0,1")
    ap.add_argument("--annot-w", type=float, default=0.0, help="Tally v2: fragment-annotation loss weight")
    ap.add_argument("--comb", action="store_true", help="rung 3: explicit +-H comb evidence per cell")
    ap.add_argument("--comb-k", default="", help="comb H shifts, e.g. =-3,-2,-1,0,1 (default -1,0,1,2,3)")
    ap.add_argument("--comb-idf", action="store_true", help="Tally v3: per comb offset, 1 - share of the group's candidates explaining the matched peak")
    ap.add_argument("--annot-height", action="store_true", help="Tally v3: annotation head predicts the matched peak's relative height")
    ap.add_argument("--comb-rel", action="store_true", help="Tally v3: matched peak's sqrt(I / I_base) per comb offset")
    ap.add_argument("--comb2-k", default="", help="Tally v3: extra H multiples on diagonal cells, e.g. =-2")
    ap.add_argument("--comb2-losses", default="", help="Tally v3: 'default' or names from NEUTRAL_LOSSES")
    ap.add_argument("--np-weight", type=float, default=0.0,
                    help="sampling weight x exp(np_weight * NP-likeness) (artifacts/library/np_score.parquet)")
    ap.add_argument("--np-score", default="artifacts/library/np_score.parquet")
    ap.add_argument("--np-monitor", default="", help="validation split scored like the monitor each eval (np_tune)")
    ap.add_argument("--ce-drop", type=float, default=0.0, help="share of training spectra with energy set unknown")
    ap.add_argument("--mine-pool", type=int, default=0,
                    help="draw this many negatives, keep --n-hard: the model's top-scored half + random rest")
    ap.add_argument("--mine-frac", type=float, default=0.5, help="share of kept negatives that are model-mined")
    ap.add_argument("--mine-teacher", choices=["live", "ema"], default="live",
                    help="which weights pick the mined negatives (ema = the slow averaged copy)")
    ap.add_argument("--mine-temp", type=float, default=0.0,
                    help="0: take the top-scored; > 0: sample mined negatives by softmax(score / T)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (eval, gate, save use the EMA)")
    ap.add_argument("--init", default="", help="weights only from a checkpoint (fine-tune: fresh optimizer, step 1)")
    ap.add_argument("--no-judge-h", action="store_true", help="v5: judge without the global spectrum summary")
    ap.add_argument("--gate-every", type=int, default=0, help="paired gate vs Dcut every N steps (pod)")
    ap.add_argument("--gate-zero", action="store_true", help="also gate the --init weights at step 0")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.arch == "v3":
        from casmi.models.sheetnet3 import SheetStore3

        store = SheetStore3(args.sheets)
    else:
        store = SheetStore(args.sheets)
    print(f"sheets {len(store):,}, compositions {len(store.mass):,}", flush=True)
    smp = make_sampler(args, store)
    if args.arch == "v3":
        from casmi.models.sheetnet3 import SheetNet3, SheetNet3Config

        cfg = SheetNet3Config(d=args.d, layers=args.layers, heads=args.heads, ff=2 * args.d,
                              max_peaks=args.max_peaks, gnn_layers=args.gnn_layers,
                              judge_hidden=args.judge_hidden or args.d,
                              cross_dim=args.cross_dim)  # fmt: skip
        cfg.judge_h = not args.no_judge_h
        cfg.mol_dropout = args.mol_dropout
        cfg.comb = args.comb
        cfg.energy_judge = args.energy_judge
        cfg.step_k = tuple(int(x) for x in args.step_k.split(",")) if args.step_k else ()
        cfg.annot_head = args.annot_w > 0
        cfg.comb_rel = args.comb_rel
        cfg.comb_idf = args.comb_idf
        cfg.annot_height = args.annot_height
        if args.comb_k:
            cfg.comb_k = tuple(int(x) for x in args.comb_k.split(","))
        cfg.comb2_k = tuple(int(x) for x in args.comb2_k.split(",")) if args.comb2_k else ()
        if args.comb2_losses:
            from casmi.models.sheetnet2 import DEFAULT_LOSSES

            cfg.comb2_losses = DEFAULT_LOSSES if args.comb2_losses == "default" else tuple(args.comb2_losses.split(","))
        net = SheetNet3(cfg)
        net.molecule_aware = True
        if args.warm_gnn and args.warm_gnn != "none":
            n = net.warm_start_gnn(torch.load(args.warm_gnn, map_location="cpu"))
            print(f"GNN warm start from {args.warm_gnn}: {n} tensors", flush=True)
        net = net.to(device)
    elif args.arch == "v2":
        from casmi.models.sheetnet2 import SheetNet2, SheetNet2Config

        cfg = SheetNet2Config(d=args.d, layers=args.layers, heads=args.heads, ff=2 * args.d,
                              max_peaks=args.max_peaks)  # fmt: skip
        net = SheetNet2(cfg).to(device)
    else:
        cfg = SheetNetConfig(d=args.d, layers=args.layers, heads=args.heads, ff=2 * args.d,
                             max_peaks=args.max_peaks)  # fmt: skip
        net = SheetNet(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / 200) * (0.5 * (1 + np.cos(np.pi * min(s / args.steps, 1.0)))),
    )
    start = 1
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)  # own checkpoint (cfg, args)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        start = int(ck["epoch"]) + 1
        print(f"resumed from {args.resume} at step {start}", flush=True)
    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        own = net.state_dict()
        grown, new = [], []
        remap = {}
        if ck.get("cfg") and args.arch == "v3":  # judge inputs mapped by column tag (comb layout changes)
            from casmi.models.sheetnet2 import judge_in_layout

            old_cfg = type(cfg)(**{kk: vv for kk, vv in ck["cfg"].items() if kk in cfg.to_dict()})
            for key, (o, nw) in zip(("judge_diag.0.weight", "judge_pair.0.weight"),
                                    zip(judge_in_layout(old_cfg), judge_in_layout(cfg), strict=True), strict=True):
                remap[key] = (o, nw)
        for k, v in ck["state"].items():
            if k not in own:
                continue
            if k in remap and own[k].shape[0] == v.shape[0]:
                o, nw = remap[k]
                if len(o) == v.shape[1] and len(nw) == own[k].shape[1]:
                    pos = {t: i for i, t in enumerate(o)}
                    w = torch.zeros_like(own[k])
                    kept = 0
                    for j, t in enumerate(nw):
                        if t in pos:
                            w[:, j] = v[:, pos[t]]
                            kept += 1
                    own[k] = w
                    grown.append(f"{k} ({kept}/{len(nw)} columns kept, {len(o) - kept} dropped)")
                    continue
            if own[k].shape == v.shape:
                own[k] = v
            elif own[k].dim() == 2 and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1]:
                w = torch.zeros_like(own[k])  # extra input columns (new features) start at zero
                w[:, : v.shape[1]] = v
                own[k] = w
                grown.append(k)
        new = [k for k in own if k not in ck["state"]]
        net.load_state_dict(own)
        print(f"init: grown {grown}; new {new}", flush=True)
        print(f"initialised from {args.init} (step {ck.get('epoch')}); judge_h {cfg.judge_h}", flush=True)
    net.annot_w = args.annot_w
    print(f"params {sum(p.numel() for p in net.parameters()):,}; device {device}", flush=True)
    hold = [smp.batch_set(holdout=True) for _ in range(args.eval_batches)] if len(smp.hold_s) else []
    trn = [smp.batch_set() for _ in range(max(2, args.eval_batches // 2))]  # training structures
    npm = _val_batches(smp, args, args.np_monitor) if args.np_monitor else []
    if args.mine_pool > args.n_hard:  # training batches carry the larger pool; eval stays at n_hard
        import dataclasses

        smp.cfg = dataclasses.replace(smp.cfg, n_hard=args.mine_pool)  # frozen config
        print(f"mining: pool {args.mine_pool} -> keep {args.n_hard} ({args.mine_frac:.0%} model-mined)", flush=True)
    stream = BatchStream(smp, args.workers, seed=args.seed)
    ema = None
    if args.ema > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
        ema.module.annot_w = args.annot_w
    evm = lambda: ema.module if ema is not None else net  # noqa: E731
    if args.init and args.gate_every and args.gate_zero:  # the starting point
        _gate(net, opt, 0, cfg, args)
    best, t0, log = -1.0, time.time(), []
    run = {"loss": [], "top1": [], "mrr": [], "cells": []}
    for step in range(start, args.steps + 1):
        b = stream.next()
        if args.ce_drop > 0:  # energy unknown for a share of spectra (the gate / test often lack it)
            b["ce"] = np.where(np.random.random(b["ce"].shape) < args.ce_drop, -1.0, b["ce"]).astype(np.float32)
        if args.mine_pool > args.n_hard:
            b = _mine(ema.module if (args.mine_teacher == "ema" and ema is not None) else net,
                      store, b, device, args)
        net.train()
        loss, top1, mrr, _n, n_cells = step_loss(net, store, b, device, args.bce_w, args.max_cells)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            ema.update_parameters(net)
        run["loss"].append(loss.item())
        run["top1"].append(top1.item())
        run["mrr"].append(mrr.item())
        run["cells"].append(n_cells)
        if step % 25 == 0:
            el = time.time() - t0
            print(f"step {step} loss {np.mean(run['loss'][-25:]):.3f} top1 {np.mean(run['top1'][-25:]):.3f} "
                  f"mrr {np.mean(run['mrr'][-25:]):.3f} cells/batch {np.mean(run['cells'][-25:]):.0f} "
                  f"{el / (step - start + 1):.2f} s/step, rss {_rss_gb():.1f} GB", flush=True)  # fmt: skip
        if hold and (step % args.eval_every == 0 or step == args.steps):
            em = evm()
            em.eval()
            with torch.no_grad():
                ev = [step_loss(em, store, hb, device, args.bce_w, args.max_cells) for hb in hold]
                ctl = {name: float(np.mean([step_loss(em, store, f(hb), device, args.bce_w,
                                                      args.max_cells)[2].item() for hb in bs]))
                       for name, f, bs in (("blank", _blank, hold), ("shuffled", _shuffled, hold),
                                           ("train", lambda x: x, trn), ("train_blank", _blank, trn),
                                           ("np", lambda x: x, npm), ("np_blank", _blank, npm)) if bs}  # fmt: skip
            m = {"loss": float(np.mean([e[0].item() for e in ev])),
                 "top1": float(np.mean([e[1].item() for e in ev])),
                 "mrr": float(np.mean([e[2].item() for e in ev])), "step": step, **ctl}  # fmt: skip
            log.append(m)
            sel = m.get("np", m["mrr"])  # checkpoint selection on the np_tune monitor when present
            improved = sel > best
            best = max(best, sel)
            print(f"  eval step {step}: holdout loss {m['loss']:.3f} top1 {m['top1']:.3f} mrr "
                  f"{m['mrr']:.3f} (vs 1 + {args.n_hard} hard negatives){' *' if improved else ''} | "
                  f"controls: holdout blank {ctl['blank']:.3f} shuffled {ctl['shuffled']:.3f}; "
                  f"train {ctl['train']:.3f} train blank {ctl['train_blank']:.3f}; "
                  + (f"NP_TUNE {ctl['np']:.3f} blank {ctl['np_blank']:.3f}; " if "np" in ctl else "")
                  + f"random "
                  f"{np.mean(1.0 / np.arange(1, args.n_hard + 2)):.3f}",
                  flush=True)  # fmt: skip
            ckpt.save_epoch(args.out, evm(), opt, step, m, improved, cfg=cfg.to_dict(),
                            args=vars(args), log=log)  # fmt: skip
        if args.gate_every and (step % args.gate_every == 0 or step == args.steps):
            _gate(evm(), opt, step, cfg, args)
    if not hold:  # no holdout (tiny smoke tables): save the final state as best
        ckpt.save_epoch(args.out, net, opt, args.steps, {"mrr": -1.0}, True, cfg=cfg.to_dict(),
                        args=vars(args), log=log)  # fmt: skip
    stream.close()
    Path(args.out).with_suffix(".json").write_text(
        json.dumps({"best_mrr": best, "log": log}, indent=1)
    )
    print(f"done; best holdout mrr {best:.3f}", flush=True)


if __name__ == "__main__":
    main()

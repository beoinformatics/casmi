"""Train the formula-word model (casmi/models/formulaword.py, meta/plan_formula_words.md).

Data: artifacts/formula_words (scripts/build_formula_words.py). True structures only, no decoys:
  loss = word cross-entropy (shared budget with 'unexplained') + w_h x H cross-entropy.
Held out: 5 % of training structures (by struct id hash), for held-out word cross-entropy.

Decision metric (lesson of 24 Nov: held-out training molecules did not predict validation):
**within-formula MRR on np_tune**, the true structure against up to --n-iso same-formula isomers
from the candidate DB, scored by the mean spectrum log-likelihood over up to 4 of its spectra
(timsTOF first). np_tune may be tuned on; np_holdout is never touched here. Also reported: the
truths' mean log-likelihood on np_tune (all spectra and timsTOF only).

Checkpoints every eval (casmi.models.ckpt.save_epoch): ``<out>`` = best np_tune MRR,
``<out stem>_last`` = latest.

    python scripts/train_formulaword.py --out artifacts/models/formulaword_v1/model.pt \
        --init-gnn artifacts/models/fragcurvecomb_w256/ep9.pt --device cuda --workers 12
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.chem import TEST_ADDUCTS, inchikey14  # noqa: E402
from casmi.models.ckpt import save_epoch  # noqa: E402
from casmi.models.featurize import INSTRUMENTS  # noqa: E402
from casmi.models.formulaword import (  # noqa: E402
    WordConfig,
    WordModel,
    collate,
    losses,
    spectrum_example,
    spectrum_ll,
)

TIMSTOF = INSTRUMENTS.index("timstof")


def held_out(struct: int) -> bool:
    return int(hashlib.md5(str(int(struct)).encode()).hexdigest()[:8], 16) / 2**32 < 0.05


class Spectra(Dataset):
    """Training spectra of the chosen structures; examples built on the fly in workers."""

    def __init__(
        self, root: Path, structs: pd.DataFrame, test: bool, max_words: int, limit=0,
        curve: bool = False, energy_dropout: float = 0.0,
    ):  # fmt: skip
        parts = [dict(np.load(f)) for f in sorted(glob.glob(str(root / "train_*.npz")))]
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        keep = np.array([held_out(s) == test for s in d["struct"]])
        self.d = {k: v[keep] for k, v in d.items()}
        if limit:
            self.d = {k: v[:limit] for k, v in self.d.items()}
        self.st, self.max_words = structs, max_words
        self.curve, self.energy_dropout = curve, energy_dropout

    def __len__(self):
        return len(self.d["row"])

    def __getitem__(self, i):
        d = self.d
        s = self.st.loc[int(d["struct"][i])]
        n = int(d["n_peaks"][i])
        ce = float(d["ce"][i])
        if self.energy_dropout and np.random.random() < self.energy_dropout:
            ce = -1.0  # shown without its energy: the h_unknown path learns a fallback
        return spectrum_example(
            s.smiles, s.formula, d["mz"][i, :n], d["share"][i, :n], float(d["prec"][i]),
            TEST_ADDUCTS[int(d["adduct"][i])], ce, int(d["instrument"][i]),
            bool(d["positive"][i]), self.max_words, curve=self.curve,
        )  # fmt: skip


def collate_ok(items):
    items = [it for it in items if it is not None]
    return collate(items) if items else None


def to_dev(b: dict, dev) -> dict:
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def np_tune_set(
    root: Path, structs: pd.DataFrame, db: str, n_iso: int, per_struct: int, seed=0,
    keep=("in_train", "in_coconut"), timstof_only: bool = False, hide_ce: bool = False,
):  # fmt: skip
    """[(truth struct id, [(smiles, formula, is_truth)], [spectrum indices])], spectra dict.
    Isomers come from the same pool as the pipeline's candidates (``db_keep``: training
    molecules and COCONUT; the gate's decoys are 100 % from it). Drawing from the whole DB
    (51 % from the pool) made the set easier than the gate (2026-11-24: formula-word 0.703 on
    it vs 0.502 on np_holdout)."""
    t = dict(np.load(root / "np_tune.npz"))
    if hide_ce:  # as most nplib gate spectra: collision energy unknown
        t["ce"] = np.full_like(t["ce"], -1.0)
    cand = pd.read_parquet(db, columns=["ik14", "smiles", "formula", *keep])
    if keep:
        cand = cand[cand[list(keep)].any(axis=1)]
    by_formula = cand.groupby("formula")
    rng = np.random.default_rng(seed)
    out = []
    for sid in np.unique(t["struct"]):
        s = structs.loc[int(sid)]
        ik = inchikey14(s.smiles)
        idx = np.flatnonzero(t["struct"] == sid)
        tims = idx[t["instrument"][idx] == TIMSTOF]
        rest = idx[t["instrument"][idx] != TIMSTOF]
        pick = np.concatenate([tims, rng.permutation(rest)])[:per_struct]
        if timstof_only:  # as the gate's np_holdout queries (all Enveda timsTOF)
            pick = tims[:per_struct]
            if not len(pick):
                continue
        if s.formula not in by_formula.groups:
            continue
        iso = by_formula.get_group(s.formula)
        iso = iso[iso.ik14 != ik]
        if not len(iso):
            continue
        iso = iso.iloc[rng.permutation(len(iso))[:n_iso]]
        cands = [(s.smiles, s.formula, True)] + [
            (r.smiles, r.formula, False) for r in iso.itertuples()
        ]
        out.append((int(sid), cands, pick))
    return out, t


@torch.no_grad()
def eval_np_tune(model, tune, t, dev, max_words, hide_ce: bool = False):
    model.eval()
    rr, ll_all, ll_tims = [], [], []
    for _sid, cands, pick in tune:
        scores = []
        for smi, formula, is_truth in cands:
            items = [
                spectrum_example(
                    smi,
                    formula,
                    t["mz"][j, : int(t["n_peaks"][j])],
                    t["share"][j, : int(t["n_peaks"][j])],
                    float(t["prec"][j]),
                    TEST_ADDUCTS[int(t["adduct"][j])],
                    -1.0 if hide_ce else float(t["ce"][j]),
                    int(t["instrument"][j]),
                    bool(t["positive"][j]),
                    max_words,
                    curve=model.cfg.curve,
                )  # fmt: skip
                for j in pick
            ]
            ok = [it for it in items if it is not None]
            if not ok:
                scores.append(-np.inf)
                continue
            ll = spectrum_ll(model, to_dev(collate(ok), dev)).cpu().numpy()
            scores.append(float(ll.mean()))
            if is_truth:
                ll_all += ll.tolist()
                tims = [
                    t["instrument"][j] == TIMSTOF
                    for j, it in zip(pick, items, strict=True)
                    if it is not None
                ]
                ll_tims += [v for v, f in zip(ll.tolist(), tims, strict=True) if f]
        s = np.array(scores)
        rr.append(1.0 / (1 + int((s[1:] >= s[0]).sum())))  # ties count against the truth
    model.train()
    return {
        "np_tune_mrr": float(np.mean(rr)) if rr else float("nan"),
        "np_tune_n": len(rr),
        "np_tune_truth_ll": float(np.mean(ll_all)) if ll_all else float("nan"),
        "np_tune_truth_ll_timstof": float(np.mean(ll_tims)) if ll_tims else float("nan"),
    }


@torch.no_grad()
def eval_heldout(model, loader, dev, max_batches: int):
    model.eval()
    cw = ch = 0.0
    n = 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        if b is None:
            continue
        a, c = losses(model, to_dev(b, dev))
        cw, ch, n = cw + float(a), ch + float(c), n + 1
    model.train()
    return {"heldout_word_ce": cw / max(n, 1), "heldout_h_ce": ch / max(n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/formula_words")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--out", default="artifacts/models/formulaword_v1/model.pt")
    ap.add_argument("--init-gnn", default="artifacts/models/fragcurvecomb_w256/ep9.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-gnn", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--w-h", type=float, default=1.0)
    ap.add_argument("--max-words", type=int, default=1024)
    ap.add_argument("--cross-layers", type=int, default=2)
    ap.add_argument("--curve", action="store_true", help="v2: breakdown curve per word")
    ap.add_argument("--energy-dropout", type=float, default=0.0, help="share shown without CE")
    ap.add_argument("--eval-every", type=int, default=2000, help="steps")
    ap.add_argument("--n-iso", type=int, default=19, help="np_tune: isomers per truth")
    ap.add_argument("--tune-spectra", type=int, default=4, help="np_tune: spectra per truth")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: training spectra")
    ap.add_argument("--tune-limit", type=int, default=0, help="smoke: np_tune truths")
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(a.data)
    structs = pd.read_parquet(root / "structures.parquet").set_index("struct")
    train = Spectra(root, structs, False, a.max_words, a.limit, a.curve, a.energy_dropout)
    test = Spectra(root, structs, True, a.max_words, a.limit // 10 if a.limit else 0, a.curve)
    tune, tdat = np_tune_set(root, structs, a.db, a.n_iso, a.tune_spectra)
    tune = tune[: a.tune_limit or None]
    print(
        f"device {dev}; {len(train):,} training / {len(test):,} held-out spectra; np_tune "
        f"{len(tune)} truths x <= {a.n_iso} isomers x <= {a.tune_spectra} spectra",
        flush=True,
    )
    cfg = WordConfig(cross_layers=a.cross_layers, max_words=a.max_words, curve=a.curve)
    model = WordModel(cfg).to(dev)
    if a.init_gnn:
        ck = torch.load(a.init_gnn, map_location="cpu", weights_only=False)
        print(f"GNN warm start from {a.init_gnn}: {model.load_gnn(ck['state'])} tensors")
    gnn = list(model.gnn.parameters())
    gid = {id(p) for p in gnn}
    rest = [p for p in model.parameters() if id(p) not in gid]
    opt = torch.optim.AdamW(
        [{"params": gnn, "lr": a.lr_gnn}, {"params": rest, "lr": a.lr}], weight_decay=a.wd
    )
    steps_total = a.epochs * (len(train) // a.batch)
    warm = max(1, steps_total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (
            min(1.0, (st + 1) / warm)
            * 0.5
            * (1 + np.cos(np.pi * min(1.0, st / max(steps_total, 1))))
        ),
    )
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters; {steps_total:,} steps",
        flush=True,
    )
    kw = dict(
        batch_size=a.batch,
        collate_fn=collate_ok,
        num_workers=a.workers,
        persistent_workers=a.workers > 0,
    )
    loader = DataLoader(train, shuffle=True, drop_last=True, **kw)
    test_loader = DataLoader(test, shuffle=False, **kw)

    def evaluate(tag, step):
        e = {
            **eval_heldout(model, test_loader, dev, 50),
            **eval_np_tune(model, tune, tdat, dev, a.max_words),
            **{
                f"{k}_noce": v
                for k, v in eval_np_tune(model, tune, tdat, dev, a.max_words, hide_ce=True).items()
                if k in ("np_tune_mrr", "np_tune_truth_ll")
            },
        }
        print(
            f"  {tag} (step {step}): np_tune within-formula MRR {e['np_tune_mrr']:.4f} "
            f"(n={e['np_tune_n']}), truth log-lik {e['np_tune_truth_ll']:.3f} "
            f"(timsTOF {e['np_tune_truth_ll_timstof']:.3f}); energy hidden: MRR "
            f"{e['np_tune_mrr_noce']:.4f}, log-lik {e['np_tune_truth_ll_noce']:.3f}; "
            f"held-out word CE {e['heldout_word_ce']:.4f}, H CE {e['heldout_h_ce']:.4f}",
            flush=True,
        )
        return e

    best = evaluate("before training", 0)["np_tune_mrr"]  # a checkpoint must beat the start
    step, done = 0, False
    for ep in range(a.epochs):
        tot, nb, t0 = 0.0, 0, time.time()
        for b in loader:
            if b is None:
                continue
            cw, ch = losses(model, to_dev(b, dev), a.w_h)
            loss = cw + ch
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot, nb = tot + loss.item(), nb + 1
            timed_out = a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes
            if step % a.eval_every == 0 or timed_out:
                e = evaluate(
                    f"epoch {ep + 1}, train loss {tot / nb:.4f}, "
                    f"{(time.time() - t0) / nb:.3f} s/step",
                    step,
                )
                mark = e["np_tune_mrr"] > best + 1e-6
                if mark:
                    best = e["np_tune_mrr"]
                save_epoch(a.out, model, opt, step, e, best=bool(mark), cfg=cfg.to_dict())
                if mark:
                    print(f"  * best np_tune MRR {best:.4f}", flush=True)
            if timed_out:
                print(f"  time limit ({a.max_minutes:.0f} min) reached", flush=True)
                done = True
                break
        if done:
            break
    e = evaluate("final", step)
    if e["np_tune_mrr"] > best + 1e-6:
        best = e["np_tune_mrr"]
        save_epoch(a.out, model, opt, step, e, best=True, cfg=cfg.to_dict())
    else:
        save_epoch(a.out, model, opt, step, e, best=False, cfg=cfg.to_dict())
    print(f"best np_tune MRR {best:.4f} -> {a.out}; done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()

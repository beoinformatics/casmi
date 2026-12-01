"""Train the peak-to-fragment cross-attention model (casmi/models/peakatom.py,
meta/plan_peakatom.md) on top of a warm-started merged two-tower model.

    python scripts/train_peakatom.py --init artifacts/models/mergedz_judge \
        --out artifacts/models/peakatom_v1 \
        --steps 12000 --batch 64 --workers 14

Loss = merged two-tower loss (InfoNCE + BCE + f·z, 64 window negatives) + w_cross * listwise CE of
the pair score s = scale * cos + s_cross over the positive and the n_cross window negatives the
two-tower model scores highest (chosen on the GPU from n_sample per example).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_contrastive import to_torch  # noqa: E402

from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.models.data import BatchStream, ContrastiveSampler, SamplerConfig  # noqa: E402
from casmi.models.merged import MergedConfig  # noqa: E402
from casmi.models.peakatom import (  # noqa: E402
    MolCache,
    PeakAtomConfig,
    PeakAtomModel,
    collate_mols,
    edge_params,
)
from casmi.models.setfp import two_head_losses  # noqa: E402


class SmilesStore:
    """Candidate-DB SMILES as one bytes buffer + offsets (no per-string Python objects, so
    forked workers share it without copy-on-write growth)."""

    def __init__(self, path: str):
        col = pq.read_table(path, columns=["smiles"]).column(0)
        col = col.cast(pa.large_string()).combine_chunks()
        _, off, data = col.buffers()
        self.off = np.frombuffer(off, np.int64)[col.offset : col.offset + len(col) + 1].copy()
        self.data = np.frombuffer(data, np.uint8).copy()

    def __call__(self, i: int) -> str:
        return self.data[self.off[i] : self.off[i + 1]].tobytes().decode()


class PeakAtomSampler(ContrastiveSampler):
    """Merged batches + molecule tensors for the positive and n_sample random window negatives
    per example (keys m_*; xsel (B, n_sample) = which of the 64 negatives they are)."""

    def setup(self, smiles: SmilesStore, pcfg: PeakAtomConfig, store: str = "", barriers=""):
        self.pcfg = pcfg
        self.smiles = smiles
        self.bar = None
        self._ep: OrderedDict = OrderedDict()
        sel = barriers if pcfg.frag_select else None
        if pcfg.d2:  # D2: per-edge bond barrier / plateau from the bond table
            from casmi.bondtable import BarrierTable

            self.bar = BarrierTable(barriers)
        if store:  # precomputed tensors for every DB row (casmi/models/molstore.py), ~30 us each
            from casmi.models.molstore import MolStore

            self.molcache = MolStore(
                store, fallback=smiles, select=sel, depth=pcfg.frag_depth, max_frags=pcfg.max_frags
            )
        else:
            self.molcache = MolCache(smiles, 30_000, pcfg.max_frags, sel, pcfg.frag_depth)

    def batch(self, holdout: bool = False) -> dict:
        b = self.batch_merged(holdout)
        n, k = b["neg_row"].shape
        ns = self.pcfg.n_sample
        w = getattr(self, "neg_w", None)
        if w is None or holdout:  # holdout batches stay uniform (comparable across runs)
            xsel = np.stack([self.rng.choice(k, size=ns, replace=False) for _ in range(n)])
        else:  # negatives that sit in the inference pool are drawn neg_pool_bias x as often
            pw = w[b["neg_row"]]
            pw = pw / pw.sum(1, keepdims=True)
            xsel = np.stack([self.rng.choice(k, size=ns, replace=False, p=pw[i]) for i in range(n)])
        rows = np.concatenate([b["pos_row"][:, None], np.take_along_axis(b["neg_row"], xsel, 1)], 1)
        mols = [self.molcache.get(int(r)) for r in rows.ravel()]
        if self.bar is not None:
            mols = [self.with_params(int(r), m) for r, m in zip(rows.ravel(), mols, strict=True)]
        mb = collate_mols(mols)
        b["xsel"] = xsel
        b.update({f"m_{key}": v for key, v in mb.items()})
        return b


def _with_params(self, row: int, m):
    if m is None:
        return None
    ep = self._ep.get(row)
    if ep is None:
        ep = edge_params(self.smiles(row), m["edges"], self.bar)
        self._ep[row] = ep
        if len(self._ep) > 50_000:
            self._ep.popitem(last=False)
    return {**m, **ep} if ep is not None else m


PeakAtomSampler.with_params = _with_params


def top_peak_term(model, b, c: int, k: int):
    """For the true candidate (column 0 of each example): its query's k largest peaks that an
    ion of one of its fragments matches should not go to 'unexplained' in the last cross layer.
    -> (loss = intensity-weighted mean of -log(1 - u), mean u on those peaks, share of the top-k
    peaks with a match). Selection and matches come from the data; u is differentiable."""
    u = model.cross[-1].last_unexpl.float()
    bsz = u.shape[0] // c
    u = u.view(bsz, c, -1)[:, 0]
    match = model.last_match.view(bsz, c, -1)[:, 0]
    w = b["tokens"][..., 1].float() * b["mask"].float()  # peak intensities, padding 0
    kk = min(k, w.shape[1])
    idx = w.topk(kk, dim=1).indices
    wt = torch.gather(w, 1, idx)
    real = wt > 0
    mt = torch.gather(match, 1, idx) & real
    ut = torch.gather(u, 1, idx)
    q = wt * mt.float()
    loss = (q * -torch.log((1 - ut).clamp(min=1e-4))).sum() / q.sum().clamp(min=1e-9)
    u_mean = float((ut.detach() * mt).sum() / mt.sum().clamp(min=1))
    cov = float(mt.sum() / real.sum().clamp(min=1))
    return loss, u_mean, cov


def pair_scores(model, b, emb, z, tok, cls, n_cross: int, train: bool):
    """Two-tower scores of [pos + sampled negatives], top-n_cross negatives by two-tower,
    cross scores for those -> (s2 (B, C), total (B, C)) with column 0 the positive."""
    bsz = emb.shape[0]
    neg_fp = torch.gather(
        b["neg_fp"], 1, b["xsel"].long()[..., None].expand(-1, -1, b["neg_fp"].shape[-1])
    )
    fps = torch.cat([b["pos_fp"][:, None], neg_fp], 1)  # (B, 1 + S, bits)
    s_all = model.scale() * torch.einsum(
        "bd,bcd->bc", emb.float(), model.mol(fps.flatten(0, 1)).view(bsz, fps.shape[1], -1).float()
    )
    top = s_all[:, 1:].detach().topk(n_cross, dim=1).indices + 1
    sel = torch.cat([torch.zeros_like(top[:, :1]), top], 1)  # (B, C)
    c = sel.shape[1]
    flat = (sel + torch.arange(bsz, device=sel.device)[:, None] * fps.shape[1]).ravel()
    mb = {k[2:]: v[flat] for k, v in b.items() if k.startswith("m_")}
    rep = lambda t: t.repeat_interleave(c, 0)  # noqa: E731
    tokens = b["tokens"]
    s_x = model.cross_score(
        rep(tok),
        rep(b["mask"]),
        rep(cls),
        rep(tokens[..., 0]),
        rep(tokens[..., 8]),
        rep(tokens[..., 1]),
        mb,
        peak_ce=rep(tokens[..., 5]),
    ).view(bsz, c)
    s2 = torch.gather(s_all, 1, sel)
    return s2, (s_x.float() if model.cfg.standalone else s2 + s_x.float())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--fp", default="artifacts/db/fp_morgan2_2048.npy")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--index", default="artifacts/train/index.npz")
    ap.add_argument(
        "--exclude-val-sim", type=float, default=None, help="override the init's (0 = keep all)"
    )
    ap.add_argument("--struct-meta", default="artifacts/train/struct_meta_pool.parquet")
    ap.add_argument("--init", required=True, help="merged model directory (config.json, model.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lr-base", type=float, default=5e-5)
    ap.add_argument("--lr-new", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--w-cross", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="CPU smoke test sizes")
    ap.add_argument(
        "--correction", action="store_true", help="cross score added to the two-tower score"
    )
    ap.add_argument("--gnn-layers", type=int, default=4)
    ap.add_argument("--cross-layers", type=int, default=2)
    ap.add_argument("--peak-self", action="store_true", help="peak self-attention per cross layer")
    ap.add_argument("--n-sample", type=int, default=23, help="window negatives with graphs")
    ap.add_argument("--n-cross", type=int, default=15, help="hardest of those in the cross loss")
    ap.add_argument("--neg-pool", default="", help="parquet (ik14): inference candidate pool")
    ap.add_argument("--mode-only", default="", choices=("", "negative", "positive"),
                    help="train on spectra of one ionization mode only")  # fmt: skip
    ap.add_argument("--resume-weights", default="", help="full model.pt to start from (fine-tune)")
    ap.add_argument("--neg-pool-bias", type=float, default=1.0,
                    help="weight of window negatives inside --neg-pool (1 = uniform)")  # fmt: skip
    ap.add_argument("--eval-batches", type=int, default=16, help="fixed holdout batches")
    ap.add_argument("--sinkhorn", type=int, default=0, help="Sinkhorn rounds per cross layer")
    ap.add_argument("--frag-cap", type=float, default=2.0, help="assignment units per fragment")
    ap.add_argument("--reverse", action="store_true", help="fragments attend to peaks first")
    ap.add_argument("--learn-cap", action="store_true", help="learned per-fragment Sinkhorn cap")
    ap.add_argument("--frag-cap-init", type=float, default=3.0)
    ap.add_argument(
        "--molstore", default="", help="precomputed molecule tensors dir (built here if missing)"
    )
    ap.add_argument("--d2", action="store_true", help="D2: corrected physics cosine as the score")
    ap.add_argument("--barriers", default="artifacts/cleave/bond_barriers")
    ap.add_argument("--w-fwd", type=float, default=0.5, help="D2: weight of 1 - cos(positive)")
    ap.add_argument("--d2-scale-init", type=float, default=10.0)
    ap.add_argument(
        "--frag-select",
        action="store_true",
        help="keep the most probable fragments (bond barriers), not the first in enumeration",
    )
    ap.add_argument(
        "--frag-logw",
        action="store_true",
        help="feed each kept fragment's physics log-weight to the model (needs --frag-select)",
    )
    ap.add_argument(
        "--cut-pools",
        action="store_true",
        help="Dcut: also pool cut-site, across-cut and rest-of-molecule atoms per fragment",
    )
    ap.add_argument("--frag-depth", type=int, default=1, choices=(1, 2), help="cleavage depth")
    ap.add_argument("--molstore-from", default="", help="copy a prebuilt store from here first")
    ap.add_argument("--max-frags", type=int, default=128, help="fragment slots incl. the molecule")
    ap.add_argument(
        "--frag-att", action="store_true", help="cut-atom attention for fragment states"
    )
    ap.add_argument(
        "--w-top",
        type=float,
        default=0.0,
        help="top-peak term: the true candidate's top-k peaks with a matching fragment ion should "
        "not be assigned to 'unexplained' (last cross layer)",
    )
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()
    if args.frag_logw and not args.frag_select:
        ap.error("--frag-logw needs --frag-select")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init = Path(args.init)
    icfg = json.loads((init / "config.json").read_text())
    mcfg = MergedConfig(**icfg["merged"])
    ia = icfg["args"]
    pcfg = PeakAtomConfig(
        gnn_layers=args.gnn_layers,
        cross_layers=args.cross_layers,
        peak_self=args.peak_self,
        sinkhorn_iters=args.sinkhorn,
        frag_cap=args.frag_cap,
        reverse=args.reverse,
        learn_cap=args.learn_cap,
        frag_cap_init=args.frag_cap_init,
        n_sample=7 if args.tiny else args.n_sample,
        n_cross=3 if args.tiny else args.n_cross,
        standalone=not args.correction,
        d2=args.d2,
        frag_select=args.frag_select,
        frag_logw=args.frag_logw,
        cut_pools=args.cut_pools,
        frag_depth=args.frag_depth,
        frag_att=args.frag_att,
        max_frags=args.max_frags,
        d2_scale_init=args.d2_scale_init,
        d2_log_a=tuple(
            json.loads(Path(args.barriers + ".json").read_text())[k]["log_a"]
            for k in ("bridge", "ring")
        )
        if args.d2
        else PeakAtomConfig.d2_log_a,
    )
    scfg = SamplerConfig(
        batch_size=args.batch,
        n_hard=ia["n_hard"],
        e180_weight=ia["e180_weight"],
        peak_dropout=ia["peak_dropout"],
        seed=args.seed,
        mode_only=args.mode_only,
        struct_meta=args.struct_meta,
        exclude_val_sim=ia["exclude_val_sim"] if args.exclude_val_sim is None else args.exclude_val_sim,  # noqa: E501
        holdout_by_family=ia["holdout_by_family"],
        max_peaks=ia["max_peaks"],
        set_k=ia["set_k"],
        set_p1=ia["set_p1"],
        set_same_inst=ia["set_same_inst"],
        int_jitter=ia["int_jitter"],
        mz_jitter_ppm=ia["mz_jitter_ppm"],
        merged=True,
    )
    t0 = time.time()
    lib = SpectralLibrary(args.library)
    fp = np.load(args.fp, mmap_mode="r")
    sampler = PeakAtomSampler(lib, fp, args.index, scfg)
    sampler.merge_cfg = mcfg
    if args.neg_pool and args.neg_pool_bias != 1.0:
        import pyarrow.parquet as pq

        pool = set(pq.read_table(args.neg_pool, columns=["ik14"]).column("ik14").to_pylist())
        dbk = pq.read_table(args.db, columns=["ik14"]).column("ik14").to_pylist()
        inp = np.fromiter((k in pool for k in dbk), bool, len(dbk))
        sampler.neg_w = np.where(inp, args.neg_pool_bias, 1.0)
        print(f"negatives: {inp.mean():.1%} of DB rows in {args.neg_pool}, weight "
              f"{args.neg_pool_bias:g}", flush=True)  # fmt: skip
    if args.molstore_from and not (Path(args.molstore) / "info.json").exists():
        # a store built once on the network volume (user, 2026-11-24): copy it to local disk
        # (memmapped random reads from the network file system would starve the loaders)
        t_cp = time.time()
        Path(args.molstore).mkdir(parents=True, exist_ok=True)
        subprocess.run(f"cp -r {args.molstore_from}/. {args.molstore}/", shell=True, check=True)
        print(f"molstore copied from {args.molstore_from} in {time.time() - t_cp:.0f}s", flush=True)
    if args.molstore and not (Path(args.molstore) / "info.json").exists():
        from casmi.models.molstore import build

        t_ms = time.time()
        sel = args.barriers if args.frag_select else None
        build(args.db, args.molstore, max_frags=pcfg.max_frags, select=sel, depth=pcfg.frag_depth)
        print(f"molstore built in {time.time() - t_ms:.0f}s", flush=True)
    sampler.setup(SmilesStore(args.db), pcfg, args.molstore, args.barriers)
    print(f"data ready in {time.time() - t0:.0f}s; device {device}", flush=True)

    model = PeakAtomModel(mcfg, pcfg)
    model.base.load_state_dict(torch.load(init / "model.pt", map_location="cpu"))
    if args.resume_weights:  # fine-tune a trained peak-atom model (same flags as its run)
        model.load_state_dict(torch.load(args.resume_weights, map_location="cpu"))
        print(f"weights from {args.resume_weights}", flush=True)
    model = model.to(device)
    base = list(model.base.parameters())
    ids = {id(p) for p in base}
    new = [p for p in model.parameters() if id(p) not in ids]
    print(
        f"base {sum(p.numel() for p in base):,} params (lr {args.lr_base}), "
        f"new {sum(p.numel() for p in new):,} (lr {args.lr_new})",
        flush=True,
    )
    opt = torch.optim.AdamW(
        [{"params": base, "lr": args.lr_base}, {"params": new, "lr": args.lr_new}],
        weight_decay=args.wd,
    )
    t_start = [time.time()]

    def progress(s):
        p = s / args.steps
        if args.max_minutes:
            p = max(p, (time.time() - t_start[0]) / (args.max_minutes * 60))
        return min(1.0, p)

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * progress(s)))
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    lib_cfg = json.loads((Path(args.library) / "config.json").read_text())
    config = {
        "model_type": "peakatom",
        "merged": mcfg.to_dict(),
        "peakatom": pcfg.to_dict(),
        "sampler": scfg.to_dict(),
        "args": vars(args),
        "init": icfg.get("args", {}),
        "preprocess_hash": lib_cfg["hash"],
        "preprocess": lib_cfg["preprocess"],
        "git_commit": commit,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    if args.d2 or args.frag_select:  # the bond table travels with the checkpoint (inference)
        for ext in (".parquet", ".json"):
            shutil.copy(args.barriers + ext, out / ("bond_barriers" + ext))
    log = (out / "log.jsonl").open("w")
    amp = dict(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")

    def step_losses(b, train: bool):
        with torch.autocast(**amp):
            emb, z, tok, cls = model.encode_spectra(b)
            lo = two_head_losses(emb, z, model.mol, model.scale(), b, 1.0, 1.0)
            s2, tot = pair_scores(model, b, emb, z, tok, cls, pcfg.n_cross, train)
        tgt = torch.zeros(len(tot), dtype=torch.long, device=tot.device)
        l_x = F.cross_entropy(tot.float(), tgt)
        top2 = (s2.argmax(1) == 0).float().mean()
        topx = (tot.argmax(1) == 0).float().mean()
        loss = lo["loss"] + args.w_cross * l_x
        l_top, u_top, cov = top_peak_term(model, b, tot.shape[1], args.top_k)
        if args.w_top > 0:
            loss = loss + args.w_top * l_top
        if args.d2 and args.w_fwd > 0:  # forward signal: the true candidate's spectrum fit
            cos = model.last_cos.view(tot.shape)[:, 0]
            cmax = float(model.last_cos.detach().max())
            if cmax > 1.01:  # a cosine above 1 is a scoring bug, not a fit
                raise RuntimeError(f"D2 cosine {cmax:.3f} > 1")
            loss = loss + args.w_fwd * (1 - cos).mean()
        step_losses.last_top = (float(l_top), u_top, cov)
        return loss, l_x, top2, topx

    # fixed holdout batches (same molecules, decoys and spectra at every check and in every run
    # with the same seed and sizes), kept on the CPU
    rng_state = sampler.rng.bit_generator.state
    sampler.rng = np.random.default_rng(10_000 + args.seed)
    eval_set = [sampler.batch(holdout=True) for _ in range(args.eval_batches)]
    sampler.rng = np.random.default_rng()
    sampler.rng.bit_generator.state = rng_state

    @torch.no_grad()
    def evaluate():
        model.eval()
        r = {
            "holdout_cross_ce": [],
            "holdout_top1_twotower": [],
            "holdout_top1_pf": [],
            "holdout_top_term": [],
            "holdout_top_unexplained": [],
            "holdout_top_matched": [],
        }
        for eb in eval_set:
            b = to_torch(eb, device)
            _, l_x, t2, tx = step_losses(b, False)
            r["holdout_cross_ce"].append(l_x.item())
            r["holdout_top1_twotower"].append(t2.item())
            r["holdout_top1_pf"].append(tx.item())
            lt, ut, cv = step_losses.last_top
            r["holdout_top_term"].append(lt)
            r["holdout_top_unexplained"].append(ut)
            r["holdout_top_matched"].append(cv)
        model.train()
        return {k: float(np.mean(v)) for k, v in r.items()}

    stream = BatchStream(sampler, args.workers, args.seed) if args.workers else None
    model.train()
    t1, run = time.time(), {"loss": [], "cross_ce": [], "top1_twotower": [], "top1_pf": []}
    t_start[0] = t1
    skipped = skipped_all = 0  # optimizer steps the fp16 GradScaler skipped (inf / NaN grads)
    for step in range(1, args.steps + 1):
        b = to_torch(stream.next() if stream else sampler.batch(), device)
        loss, l_x, t2, tx = step_losses(b, True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale0 = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.is_enabled() and scaler.get_scale() < scale0:
            skipped += 1
            skipped_all += 1
        if step == 300 and skipped_all > 240:
            raise SystemExit(f"{skipped_all} of 300 steps skipped by the GradScaler: inf/NaN grads")
        sched.step()
        for k, v in zip(run, (loss, l_x, t2, tx), strict=True):
            run[k].append(v.item())
        timed_out = args.max_minutes and time.time() - t1 > args.max_minutes * 60
        if step % args.eval_every == 0 or step == args.steps or timed_out:
            rec = {
                "step": step,
                **{k: float(np.mean(v)) for k, v in run.items()},
                "s_per_step": (time.time() - t1) / step,
                "amp_scale": scaler.get_scale() if scaler.is_enabled() else 1.0,
                "skipped_steps": skipped,
                **evaluate(),
            }
            run = {k: [] for k in run}
            skipped = 0
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save(model.state_dict(), out / "model.pt")
        if timed_out:
            print(f"max-minutes reached at step {step}", flush=True)
            break
    if stream:
        stream.close()
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()

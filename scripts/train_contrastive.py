"""Train the contrastive spectrum <-> fingerprint model.

    python scripts/train_contrastive.py --steps 200 --tiny          # CPU smoke test
    python scripts/train_contrastive.py --steps 30000 --out artifacts/models/v1   # GPU
    python scripts/train_contrastive.py --set-k 6 --tiny --steps 50    # set model smoke test

Saves <out>/model.pt (state_dict) + <out>/config.json (encoder, sampler, preprocessing hash,
split hash, git commit) + <out>/log.jsonl. fp16 autocast on CUDA (T4/P100-compatible).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from casmi.candidates.library import SpectralLibrary
from casmi.models.data import BatchStream, ContrastiveSampler, SamplerConfig, tanimoto_packed
from casmi.models.dreams_adapter import AdapterConfig, DreamsAdapterModel
from casmi.models.encoders import ContrastiveModel, EncoderConfig, info_nce
from casmi.models.merged import MergedConfig, MergedModel
from casmi.models.setfp import SetConfig, SetModel, merged_losses, set_losses

_BITS = None


def unpack_bits(x: torch.Tensor, n_bits: int = 2048) -> torch.Tensor:
    """(..., n_bits/8) uint8 -> (..., n_bits) float32; same bit order as np.unpackbits."""
    global _BITS
    if _BITS is None or _BITS.device != x.device:
        _BITS = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=x.device)
    return ((x.unsqueeze(-1) & _BITS) > 0).flatten(-2)[..., :n_bits].float()


def to_torch(b: dict, device) -> dict:
    out = {k: torch.from_numpy(np.asarray(v)).to(device, non_blocking=True) for k, v in b.items()}
    out["pos_fp"], out["neg_fp"] = unpack_bits(out["pos_fp"]), unpack_bits(out["neg_fp"])
    return out


def forward(model, b):
    if hasattr(model, "encode_batch"):  # merged-spectrum model
        s = model.encode_batch(b)
        pos = model.mol(b["pos_fp"])
        bsz, k, nb = b["neg_fp"].shape
        return s, pos, model.mol(b["neg_fp"].view(-1, nb)).view(bsz, k, -1)
    s = model.spec(
        b["peaks"], b["mask"], b["adduct"], b["mode"], b["instrument"], b["ce"], b["precursor_mz"]
    )
    pos = model.mol(b["pos_fp"])
    bsz, k, nb = b["neg_fp"].shape
    neg = model.mol(b["neg_fp"].view(-1, nb)).view(bsz, k, -1)
    return s, pos, neg


def build_dreams_cache(lib, index_path, out, ckpt, device, chunk=8192) -> None:
    """One pass of frozen DreaMS over the training index -> (N_index, 2048) float16 .npy."""
    from casmi.models.dreams import load_backbone
    from casmi.models.dreams_adapter import D_SUMMARY, embed_rows

    rows = np.load(index_path)["rows"]
    bb = load_backbone(ckpt).to(device).eval()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp.npy"
    mm = np.lib.format.open_memmap(tmp, "w+", np.float16, (len(rows), D_SUMMARY))
    prec = lib.meta.precursor_mz.to_numpy()
    t0 = time.time()
    for s in range(0, len(rows), chunk):
        r = rows[s : s + chunk]
        mm[s : s + len(r)] = embed_rows(bb, [lib.spectrum(int(x)) for x in r], prec[r], device)
        if (s // chunk) % 25 == 0:
            print(
                f"dreams cache {s + len(r):,}/{len(rows):,} ({time.time() - t0:.0f}s)", flush=True
            )
    mm.flush()
    del mm
    Path(tmp).rename(out)
    del bb
    if device.type == "cuda":
        torch.cuda.empty_cache()


def two_head(model, b, w_bce, w_fz):
    if hasattr(model, "heads_batch"):
        return merged_losses(model, b, w_bce, w_fz)
    return set_losses(model, b, w_bce, w_fz)


@torch.no_grad()
def evaluate_set(model, sampler, device, n_batches=4, w_bce=1.0, w_fz=1.0) -> dict:
    """Set model holdout: top-1 vs own hard negatives for the emb and the f·z head."""
    model.eval()
    rec: dict = {}
    for _ in range(n_batches):
        b = to_torch(sampler.batch(holdout=True), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            o = two_head(model, b, w_bce, w_fz)
        sp = (o["e"] * o["pos"]).sum(-1, keepdim=True)
        sn = torch.einsum("bd,bkd->bk", o["e"], o["neg"])
        fp_ = (o["z"] * b["pos_fp"]).sum(-1, keepdim=True)
        fn = torch.einsum("bn,bkn->bk", o["z"], b["neg_fp"])
        single = ~b["smask"][:, 1] if "smask" in b else b["counts"][:, 0] < 0.2
        vals = {
            "holdout_loss": o["loss"].item(),
            "holdout_bce": o["bce"].item(),
            "holdout_top1_vs_hard": (sp > sn.max(-1, keepdim=True).values).float().mean().item(),
            "holdout_top1_fz": (fp_ > fn.max(-1, keepdim=True).values).float().mean().item(),
            "holdout_top1_single": (sp > sn.max(-1, keepdim=True).values)[single]
            .float()
            .mean()
            .item(),
        }
        for k_, v in vals.items():
            rec.setdefault(k_, []).append(v)
    model.train()
    return {k_: float(np.nanmean(v)) for k_, v in rec.items()}


@torch.no_grad()
def evaluate(model, sampler, device, n_batches=4) -> dict:
    """Holdout structures: top-1 accuracy of the positive among its own hard negatives."""
    model.eval()
    acc, loss = [], []
    for _ in range(n_batches):
        b = to_torch(sampler.batch(holdout=True), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            s, pos, neg = forward(model, b)
            loss.append(info_nce(s, pos, neg, model.scale()).item())
            sp = (s * pos).sum(-1, keepdim=True)
            sn = torch.einsum("bd,bkd->bk", s, neg)
            acc.append((sp > sn.max(-1, keepdim=True).values).float().mean().item())
    model.train()
    return {"holdout_loss": float(np.mean(loss)), "holdout_top1_vs_hard": float(np.mean(acc))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--fp", default="artifacts/db/fp_morgan2_2048.npy")
    ap.add_argument("--index", default="artifacts/train/index.npz")
    ap.add_argument("--out", default="artifacts/models/smoke")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-hard", type=int, default=16)
    ap.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--dropout", type=float, default=0.1, help="encoder dropout")
    ap.add_argument("--e180-weight", type=float, default=0.5, help="enveda-180-only structures")
    ap.add_argument("--peak-dropout", type=float, default=0.0, help="peak dropout augmentation")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--tiny", action="store_true", help="small model for CPU smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="forked batch workers (0 = inline)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop and save after this")
    # family-aware training (scripts/build_struct_meta.py; EXPERIMENTS 2026-11-17)
    ap.add_argument("--struct-meta", default="", help="artifacts/train/struct_meta.parquet")
    ap.add_argument(
        "--exclude-val-sim",
        type=float,
        default=0.0,
        help="drop training structures with max Tanimoto >= this to any validation answer",
    )
    ap.add_argument(
        "--family-power", type=float, default=0.0, help="positive weight = family size^-power"
    )
    ap.add_argument(
        "--near-neg-frac",
        type=float,
        default=0.0,
        help="share of hard negatives taken as the mass window's most similar structures",
    )
    ap.add_argument(
        "--holdout-by-family", action="store_true", help="monitoring holdout = scaffold families"
    )
    # set model (casmi/models/setfp.py, meta/plan_set_model.md)
    ap.add_argument("--set-k", type=int, default=0, help="spectra per example (0 = gpu3-style)")
    ap.add_argument("--set-p1", type=float, default=0.25, help="share of single-spectrum examples")
    ap.add_argument("--set-same-inst", type=float, default=0.5)
    ap.add_argument("--int-jitter", type=float, default=0.0)
    ap.add_argument("--mz-jitter-ppm", type=float, default=0.0)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument(
        "--dreams-cache",
        default="",
        help="frozen DreaMS summaries .npy (built here on first use) -> DreaMS adapter model",
    )
    ap.add_argument("--dreams-ckpt", default="data/external/dreams/ssl_model.ckpt")
    ap.add_argument("--adapter-d", type=int, default=512)
    ap.add_argument("--adapter-layers", type=int, default=2)
    ap.add_argument(
        "--dreams-finetune",
        type=int,
        default=0,
        help="> 0: fine-tune the last k DreaMS layers, inputs built live (no cache needed)",
    )
    ap.add_argument("--backbone-lr", type=float, default=3e-5)
    ap.add_argument("--init", default="", help="warm start: model.pt to load (non-strict)")
    ap.add_argument("--n-local", type=int, default=4)
    ap.add_argument("--n-set", type=int, default=2)
    ap.add_argument("--w-bce", type=float, default=1.0, help="fingerprint-bit BCE weight")
    ap.add_argument("--w-fz", type=float, default=1.0, help="f·z ranking loss weight")
    ap.add_argument("--merged", action="store_true", help="merged-spectrum model (needs --set-k)")
    ap.add_argument(
        "--monomer-view",
        action="store_true",
        help="non-test adducts seen as the monomer (use with an --all-adducts index)",
    )
    ap.add_argument("--z-head", action="store_true", help="merged model: add the f·z bit head")
    ap.add_argument(
        "--merged-dreams",
        action="store_true",
        help="merged model + frozen DreaMS per-peak states (hybrid; DreaMS runs live)",
    )
    ap.add_argument("--d-ff", type=int, default=0, help="merged model FFN width (0 = 4 x d)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = (
        EncoderConfig(
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            mol_hidden=256,
            d_emb=64,
            dropout=args.dropout,
        )
        if args.tiny
        else EncoderConfig(dropout=args.dropout)
    )
    scfg = SamplerConfig(
        batch_size=args.batch,
        n_hard=args.n_hard,
        e180_weight=args.e180_weight,
        peak_dropout=args.peak_dropout,
        seed=args.seed,
        struct_meta=args.struct_meta,
        exclude_val_sim=args.exclude_val_sim,
        family_power=args.family_power,
        near_neg_frac=args.near_neg_frac,
        holdout_by_family=args.holdout_by_family,
        max_peaks=args.max_peaks,
        set_k=args.set_k,
        set_p1=args.set_p1,
        set_same_inst=args.set_same_inst,
        int_jitter=args.int_jitter,
        mz_jitter_ppm=args.mz_jitter_ppm,
        merged=args.merged,
        monomer_view=args.monomer_view,
        dreams_cache="" if args.dreams_finetune else args.dreams_cache,
        dreams_live=args.dreams_finetune > 0,
    )
    t0 = time.time()
    idx_info = json.loads((Path(args.index).parent / "info.json").read_text())
    # simulated / external spectra referenced by the index (scripts/simulate_library.py)
    lib = SpectralLibrary(args.library, extra=idx_info.get("library_extra", []))
    fp = np.load(args.fp, mmap_mode="r")
    if args.dreams_cache and not args.dreams_finetune and not Path(args.dreams_cache).exists():
        build_dreams_cache(lib, args.index, args.dreams_cache, args.dreams_ckpt, device)
    sampler = ContrastiveSampler(lib, fp, args.index, scfg)
    print(
        f"data ready in {time.time() - t0:.0f}s: {len(sampler):,} train structures, "
        f"{len(sampler.hold_s):,} holdout; device {device}",
        flush=True,
    )
    b0 = sampler.batch()  # sampler check (family-aware options): what do the negatives look like?
    sims = [tanimoto_packed(b0["pos_fp"][i], b0["neg_fp"][i]) for i in range(len(b0["pos_fp"]))]
    print(
        f"sampler check: {getattr(sampler, 'n_excluded', 0):,} structures excluded; first batch "
        f"Tanimoto(negatives, positive) mean {np.mean([x.mean() for x in sims]):.3f}, "
        f"max {np.mean([x.max() for x in sims]):.3f}",
        flush=True,
    )

    setcfg, mcfg, acfg = None, None, None
    if args.dreams_cache or args.dreams_finetune:
        acfg = AdapterConfig(
            d_model=args.adapter_d,
            n_layers=args.adapter_layers,
            dropout=args.dropout,
            dreams_ckpt=args.dreams_ckpt,
            finetune_layers=args.dreams_finetune,
        )
        model = DreamsAdapterModel(acfg)
        if args.dreams_finetune:
            from casmi.models.dreams import load_backbone

            model.ft.load_state_dict(load_backbone(args.dreams_ckpt).state_dict())
        model = model.to(device)
    elif args.merged:
        mcfg = (
            MergedConfig(
                d_model=64,
                n_layers=2,
                n_heads=4,
                d_ff=128,
                mol_hidden=256,
                d_emb=64,
                dropout=args.dropout,
                max_peaks=args.max_peaks,
                z_head=args.z_head,
            )
            if args.tiny
            else MergedConfig(
                d_model=args.d_model,
                n_layers=args.n_local,
                d_ff=args.d_ff or 4 * args.d_model,
                dropout=args.dropout,
                max_peaks=args.max_peaks,
                z_head=args.z_head,
                dreams=args.merged_dreams,
                dreams_ckpt=args.dreams_ckpt,
            )
        )
        sampler.merge_cfg = mcfg
        model = MergedModel(mcfg).to(device)
        if mcfg.dreams:
            from casmi.models.dreams import load_backbone

            model.attach_backbone(load_backbone(args.dreams_ckpt).to(device))
    elif args.set_k:
        setcfg = (
            SetConfig(
                d_model=64,
                n_local=1,
                n_set=1,
                n_heads=4,
                d_ff=128,
                mol_hidden=256,
                d_emb=64,
                dropout=args.dropout,
                max_peaks=args.max_peaks,
            )
            if args.tiny
            else SetConfig(
                d_model=args.d_model,
                n_local=args.n_local,
                n_set=args.n_set,
                d_ff=4 * args.d_model,
                dropout=args.dropout,
                max_peaks=args.max_peaks,
            )
        )
        model = SetModel(setcfg).to(device)
    else:
        model = ContrastiveModel(enc).to(device)
    if args.init:
        sd = torch.load(args.init, map_location=device)
        miss, unexp = model.load_state_dict(sd, strict=False)
        # new modules: the fine-tuned backbone (from the DreaMS ckpt), the hybrid projections
        miss = [k for k in miss if not k.startswith(("ft.", "enc.dproj.", "enc.dcls."))]
        print(f"init from {args.init}: missing {miss}, unexpected {unexp}", flush=True)
        assert not miss and not unexp
    two_heads = bool(setcfg) or bool(mcfg and mcfg.z_head)
    n_params = sum(p.numel() for p in model.parameters())
    bb = [p for n, p in model.named_parameters() if n.startswith("ft.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("ft.")]
    groups = [{"params": rest}] + ([{"params": bb, "lr": args.backbone_lr}] if bb else [])
    if bb:
        print(f"fine-tuning {sum(p.numel() for p in bb):,} backbone parameters", flush=True)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    t_start = [time.time()]

    def progress(s: int) -> float:
        """Share of the run done: by steps, or by wall clock under --max-minutes (whichever is
        further), so a time-capped run still completes its cosine decay."""
        p = s / args.steps
        if args.max_minutes:
            p = max(p, (time.time() - t_start[0]) / (args.max_minutes * 60))
        return min(1.0, p)

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * progress(s))),
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lib_cfg = json.loads((Path(args.library) / "config.json").read_text())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    config = {
        **({"model_type": "setfp", "set": setcfg.to_dict()} if setcfg else {}),
        **({"model_type": "merged", "merged": mcfg.to_dict()} if mcfg else {}),
        **({"model_type": "dreams", "adapter": acfg.to_dict()} if acfg else {}),
        "encoder": enc.to_dict(),
        "sampler": scfg.to_dict(),
        "args": vars(args),
        "preprocess_hash": lib_cfg["hash"],
        "preprocess": lib_cfg["preprocess"],
        "train_info": json.loads((Path(args.index).parent / "info.json").read_text()),
        "git_commit": commit,
        "n_params": n_params,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log = (out / "log.jsonl").open("w")

    stream = BatchStream(sampler, args.workers, args.seed) if args.workers else None
    model.train()
    t1, run_loss = time.time(), []
    t_start[0] = t1
    for step in range(1, args.steps + 1):
        b = to_torch(stream.next() if stream else sampler.batch(), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            if two_heads:
                loss = two_head(model, b, args.w_bce, args.w_fz)["loss"]
            else:
                s, pos, neg = forward(model, b)
                loss = info_nce(s, pos, neg, model.scale())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss.append(loss.item())
        timed_out = args.max_minutes and time.time() - t1 > args.max_minutes * 60
        if step % args.eval_every == 0 or step == args.steps or timed_out:
            rec = {
                "step": step,
                "loss": float(np.mean(run_loss)),
                "lr": sched.get_last_lr()[0],
                "scale": model.scale().item(),
                "s_per_step": (time.time() - t1) / step,
                **(
                    evaluate_set(model, sampler, device, w_bce=args.w_bce, w_fz=args.w_fz)
                    if two_heads
                    else evaluate(model, sampler, device)
                ),
            }
            run_loss = []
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

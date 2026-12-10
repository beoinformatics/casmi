"""Training path vs production path on the SAME examples (8 Dec).

Rebuilds the trainer's sampler from the checkpoint's saved args (same seed -> same Tanimoto
holdout), draws honest-holdout batches, and scores each example (true structure + its hard
negatives, one spectrum) three ways:

  A  trainer path:     net.summarise + candidate_scores3 / candidate_scores (= the monitor)
  B  production path:  casmi.models.sheet_scorer.SheetScorer._score_idx with the batch's own
                       spectrum, adduct, mode, instrument and energy
  C  production path with the gate's defaults: raw library spectrum, timsTOF, energy unknown

MRR (0-1, higher is better; ties count against the truth) per path, and the share of examples
whose rank differs between A and B. A != B means the two code paths disagree (a bug).

    python scripts/diag_sheetnet_paths.py --model M [--batches 8]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_sheetnet as T  # noqa: E402

from casmi.models import featurize as feat  # noqa: E402
from casmi.models.sheet_scorer import SheetScorer  # noqa: E402


def rr(s: np.ndarray) -> float:
    s = np.where(np.isfinite(s), s, -np.inf)
    return 1.0 / (1 + int((s[1:] >= s[0]).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--out", default="", help="report file (pod runs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ck["args"])
    args.device = a.device
    sc = SheetScorer(a.model, args.sheets, device=a.device)
    net, store, dev = sc.net, sc.store, sc.device
    net.eval()
    smp = T.make_sampler(args, store)
    inv_add = {v: k for k, v in feat.ADDUCT_INDEX.items()}
    lib = smp.lib
    hold = [smp.batch_set(holdout=True) for _ in range(a.batches)]
    out = {"A": [], "B": [], "C": []}
    for hb in hold:
        groups = [[int(p), *map(int, ng)] for p, ng in zip(hb["pos_sheet"], hb["neg_sheet"], strict=True)]
        with torch.no_grad():
            ctx = net.summarise(T.to_device(hb, dev))
            if getattr(net, "molecule_aware", False):
                from casmi.models.sheetnet3 import candidate_scores3

                sa = candidate_scores3(net, ctx, store, groups, dev)
            else:
                gc = T.group_cells(store, groups, max_cells=args.max_cells)
                sa = T.candidate_scores(net, ctx, store, gc, dev)
        for i, g in enumerate(groups):
            out["A"].append(rr(sa[i].float().cpu().numpy()))
            m = hb["mask"][i, 0]
            mz, it = hb["peaks"][i, 0, m, 0], hb["peaks"][i, 0, m, 1]
            sign = -1.0 if hb["mode"][i, 0] == 1 else 1.0
            ce = float(hb["ce"][i, 0])
            sc.adducts = [inv_add.get(int(hb["adduct"][i, 0]), "other")]
            sc.instrument = int(hb["instrument"][i, 0])
            spec = (mz, it, float(hb["precursor_mz"][i, 0]), sign, ce if ce >= 0 else np.nan)
            out["B"].append(rr(sc._score_idx(g, [spec])))
            # gate defaults: raw library spectrum of the same row, timsTOF, energy unknown
            row = _row_of(smp, hb, i)
            if row is not None:
                mz2, it2 = lib.spectrum(row)
                sc.instrument = feat.INSTRUMENTS.index("timstof")
                spec2 = (mz2, it2, float(lib.meta.precursor_mz.iat[row]), sign, np.nan)
                sc.adducts = [str(lib.meta.adduct.iat[row])]
                out["C"].append(rr(sc._score_idx(g, [spec2])))
    a_, b_ = np.array(out["A"]), np.array(out["B"])
    extra = _split_and_validation(a, args, net, store, dev, smp, hold)
    lines = [f"honest-holdout examples {len(a_)}; MRR (0-1, higher better; random "
             f"{np.mean(1 / np.arange(1, args.n_hard + 2)):.3f})",
             f"  A trainer path     {a_.mean():.3f}",
             f"  B production path  {b_.mean():.3f}   (rank differs from A in {np.mean(~np.isclose(a_, b_)):.1%})"]
    if out["C"]:
        lines.append(f"  C gate defaults    {np.mean(out['C']):.3f}   (n {len(out['C'])})")
    lines += extra
    print("\n".join(lines), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"done in {(time.time() - t0) / 60:.0f} min", flush=True)


def _mrr_trainer(net, store, dev, hb, blank: bool = False) -> np.ndarray:
    groups = [[int(p), *map(int, ng)] for p, ng in zip(hb["pos_sheet"], hb["neg_sheet"], strict=True)]
    if blank:
        hb = T._blank(hb)
    with torch.no_grad():
        ctx = net.summarise(T.to_device(hb, dev))
        if getattr(net, "molecule_aware", False):
            from casmi.models.sheetnet3 import candidate_scores3

            sa = candidate_scores3(net, ctx, store, groups, dev)
        else:
            gc = T.group_cells(store, groups, max_cells=0)
            sa = T.candidate_scores(net, ctx, store, gc, dev)
    return np.array([rr(x.float().cpu().numpy()) for x in sa])


def _split_and_validation(a, args, net, store, dev, smp, hold) -> list[str]:
    """(1) honest holdout split by chemistry (enveda-180-only vs other structures);
    (2) the validation answers scored exactly like the monitor (training-index spectra,
    trainer-style same-formula negatives), real and blank."""
    import pandas as pd
    import pyarrow.parquet as pq

    out = []
    # (1) the hold batches' positives: per-example MRR by chemistry group
    mrr, e180 = [], []
    for hb in hold:
        mrr.append(_mrr_trainer(net, store, dev, hb))
        pos_u = np.searchsorted(smp.u, smp.struct[[int(np.flatnonzero(smp.rows == r)[0]) for r in hb["row"]]])
        e180.append(smp.w_u[pos_u] < 1.0)
    mrr, e180 = np.concatenate(mrr), np.concatenate(e180)
    out.append(f"  honest holdout by chemistry: enveda-180-only {mrr[e180].mean():.3f} (n {e180.sum()}), "
               f"other libraries {mrr[~e180].mean():.3f} (n {(~e180).sum()})")
    # (2) validation answers scored like the monitor: one library spectrum (the gate's query rows),
    # trainer-style same-formula negatives from the sampler, gate defaults (timsTOF, energy unknown)
    from casmi.models import featurize as feat

    t = pd.read_parquet("build/query_rows_paired.parquet")
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet", columns=["qid", "ik14", "is_answer", "split"])
    w = w[w.is_answer & (w.split != "np_tune")].drop_duplicates("qid").set_index("qid")
    db_ik = pq.read_table(args.db, columns=["ik14"]).column("ik14").to_numpy(zero_copy_only=False)
    row_of_ik = {str(k): r for r, k in enumerate(db_ik)}
    lib, p = smp.lib, args.max_peaks
    real, blank, n_skip = [], [], 0
    for q, rows, ads in zip(t.qid, t.rows, t.adducts, strict=True):
        if q not in w.index:
            continue
        st = row_of_ik.get(str(w.ik14[q]))
        if st is None or smp.sheet_of[st] < 0:
            n_skip += 1
            continue
        c = np.arange(smp.win_lo[st], smp.win_hi[st])
        c = c[(c != st) & (smp.sheet_of[c] >= 0)]
        if int((smp.formula_code[c] == smp.formula_code[st]).sum()) < args.n_hard:
            n_skip += 1
            continue
        neg = smp._hard_negatives(np.array([st]))[0]
        r0 = int(rows[0])
        mz, it = lib.spectrum(r0)
        if len(mz) > p:
            keep = np.sort(np.argpartition(-it, p - 1)[:p])
            mz, it = mz[keep], it[keep]
        n = len(mz)
        hb = {"peaks": np.zeros((1, 1, p, 2), np.float32), "mask": np.zeros((1, 1, p), bool),
              "smask": np.ones((1, 1), bool),
              "adduct": np.array([[feat.ADDUCT_INDEX.get(str(ads[0]), feat.ADDUCT_INDEX["other"])]]),
              "mode": np.array([[int(str(ads[0]).endswith("-"))]]),
              "instrument": np.array([[feat.INSTRUMENTS.index("timstof")]]),
              "ce": np.full((1, 1), -1.0, np.float32),
              "precursor_mz": np.array([[lib.meta.precursor_mz.iat[r0]]], np.float32),
              "pos_sheet": smp.sheet_of[[st]], "neg_sheet": smp.sheet_of[neg][None]}  # fmt: skip
        hb["peaks"][0, 0, :n, 0], hb["peaks"][0, 0, :n, 1], hb["mask"][0, 0, :n] = mz, it, True
        real.append(_mrr_trainer(net, store, dev, hb)[0])
        blank.append(_mrr_trainer(net, store, dev, hb, blank=True)[0])
    out.append(f"  validation answers via the trainer path (library spectrum, trainer-style negatives, "
               f"gate defaults): real {np.mean(real):.3f}, blank {np.mean(blank):.3f} (n {len(real)}, "
               f"skipped {n_skip}: no sheet or < {args.n_hard} isomers)")
    return out


def _row_of(smp, hb, i):
    """Library row of example i's (first) spectrum."""
    return int(hb["row"][i]) if "row" in hb else None


if __name__ == "__main__":
    main()

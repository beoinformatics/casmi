"""Gate for SheetNet: within-formula MRR@25 on the validation structures (the 19 Nov model-channel
gate: truth ranked by the model score alone among the main-pool structures with the truth's
formula; merged_judge 0.456 np / 0.559 nplib, reference FPNet 0.639 / 0.739).

Query = up to --k library spectra of the structure (test adducts, not junk; the structure's own
spectra are the query, as in c2 where the model never saw them: SheetNet trains with family-level
exclusion of validation relatives). Candidates = artifacts/db_np rows with the truth's formula
that have a sheet (the truth must be among them). Score = candidate log-likelihood ratio
(casmi.models.sheetnet.candidate_scores). Reports MRR@25 and top-1 (higher is better), the
random-order expectation, and the median group size, per split.

    python scripts/eval_sheetnet.py --model artifacts/models/sheetnet_v0/model.pt \
        --splits np_holdout nplib_holdout --k 6
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from casmi import chem, io
from casmi.candidates.library import SpectralLibrary
from casmi.models import featurize as feat
from casmi.models.sheetnet import (
    SheetNet,
    SheetNetConfig,
    SheetStore,
    candidate_scores,
    candidate_scores_sum,
    load_sheetnet,
    group_cells,
)
from casmi.pipeline import library_junk


def spectra_batch(lib, rows, extra, max_peaks: int) -> dict:
    k = len(rows)
    out = {
        "peaks": np.zeros((1, k, max_peaks, 2), np.float32),
        "mask": np.zeros((1, k, max_peaks), bool),
        "smask": np.ones((1, k), bool),
        "adduct": np.zeros((1, k), np.int64),
        "mode": np.zeros((1, k), np.int64),
        "instrument": np.zeros((1, k), np.int64),
        "ce": np.full((1, k), -1.0, np.float32),
        "precursor_mz": np.zeros((1, k), np.float32),
    }
    for j, r in enumerate(rows):
        mz, it = lib.spectrum(int(r))
        mz, it = np.asarray(mz, np.float32), np.asarray(it, np.float32)
        if len(mz) > max_peaks:
            keep = np.sort(np.argpartition(-it, max_peaks - 1)[:max_peaks])
            mz, it = mz[keep], it[keep]
        n = len(mz)
        out["peaks"][0, j, :n, 0], out["peaks"][0, j, :n, 1], out["mask"][0, j, :n] = mz, it, True
        out["adduct"][0, j] = feat.ADDUCT_INDEX.get(lib.adduct_arr[r], feat.ADDUCT_INDEX["other"])
        out["mode"][0, j] = int(lib.mode[r] == "negative")
        out["instrument"][0, j] = feat.INSTRUMENTS.index(
            feat.instrument_family(extra.instrument_type.get(r, ""))
        )
        v = extra.collision_energy_ev.get(r)
        if v is not None and len(v) and np.isfinite(v).any():
            out["ce"][0, j] = float(np.nanmean(v))
        out["precursor_mz"][0, j] = float(lib.meta.precursor_mz.iat[r])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheets", default="artifacts/sheets")
    ap.add_argument("--splits", nargs="+", default=["np_holdout", "nplib_holdout"])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-rivals", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="structures per split (0 = all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--agg",
        default="auto",
        choices=["auto", "mean", "sum"],
        help="mean of spectrum summaries (v0) or sum of per-spectrum scores (v1)",
    )
    a = ap.parse_args()
    device = torch.device(a.device)
    net = load_sheetnet(a.model, device)
    ck = {"args": net.ckpt_args}
    agg = a.agg
    if agg == "auto":
        agg = "sum" if int((ck.get("args") or {}).get("set_k", 4)) == 1 else "mean"
    print(f"aggregation over a molecule's spectra: {agg}", flush=True)
    store = SheetStore(a.sheets)
    lib = SpectralLibrary("artifacts/library")
    meta = lib.meta
    ok = (
        (~library_junk(meta))
        & meta.adduct.isin(chem.TEST_ADDUCTS).to_numpy()
        & (meta.n.to_numpy() > 0)
    )
    s = pd.read_parquet("artifacts/splits/structures.parquet")
    db = pq.read_table(
        "artifacts/db_np/candidates.parquet", columns=["ik14", "formula"]
    ).to_pandas()
    db["sheet"] = db.ik14.map(store.index).fillna(-1).astype(int)
    db = db[db.sheet >= 0]
    by_formula = db.groupby("formula").sheet.apply(np.array).to_dict()
    truth_formula = dict(zip(db.ik14, db.formula, strict=True))
    truth_sheet = dict(zip(db.ik14, db.sheet, strict=True))
    rng = np.random.default_rng(a.seed)
    rows_of = (
        pd.Series(np.flatnonzero(ok)).groupby(meta.ik14.to_numpy()[ok]).apply(np.array).to_dict()
    )
    for split in a.splits:
        iks = s[s.split == split].ik14.tolist()
        if a.limit:
            iks = iks[: a.limit]
        picks = {}
        for ik in iks:
            r = rows_of.get(ik)
            if r is None or ik not in truth_sheet:
                continue
            picks[ik] = rng.choice(r, size=min(a.k, len(r)), replace=False) if len(r) > a.k else r
        all_rows = np.sort(np.concatenate(list(picks.values()))) if picks else np.array([], int)
        extra = io.read_rows("data/raw/train.parquet", all_rows,
                             ["collision_energy_ev", "instrument_type"])  # fmt: skip
        extra.index = all_rows
        res, t0 = [], time.time()
        for ik, rows in picks.items():
            f = truth_formula[ik]
            group = by_formula[f]
            rivals = group[group != truth_sheet[ik]]
            if len(rivals) > a.max_rivals:
                rivals = rng.choice(rivals, size=a.max_rivals, replace=False)
            idxs = [int(truth_sheet[ik]), *map(int, rivals)]
            b = {k_: torch.as_tensor(v, device=device) for k_, v in
                 spectra_batch(lib, rows, extra, net.cfg.max_peaks).items()}  # fmt: skip
            with torch.no_grad():
                gc = group_cells(store, [idxs])
                if agg == "sum":
                    sc = candidate_scores_sum(net, net.summarise_each(b), store, gc, device)
                else:
                    sc = candidate_scores(net, net.summarise(b), store, gc, device)[0]
                sc = sc.cpu().numpy()
            rank = 1 + int((sc[1:] > sc[0]).sum())
            n = len(idxs)
            res.append({"ik14": ik, "n_spec": len(rows), "group": n, "rank": rank,
                        "rr": 1.0 / rank if rank <= 25 else 0.0,
                        "rand": float(np.mean([1.0 / r for r in range(1, min(n, 25) + 1)] + [0.0] * max(0, n - 25)))})  # fmt: skip
        d = pd.DataFrame(res)
        dt = time.time() - t0
        print(f"{split}: {len(d)} structures ({len(iks) - len(d)} skipped: no spectra or not in the "
              f"pool), {dt / max(len(d), 1):.2f} s each; MRR@25 (higher better) **{d.rr.mean():.3f}**, "
              f"top-1 {(d['rank'] == 1).mean():.3f}, random-order MRR {d['rand'].mean():.3f}; "
              f"group size median {d.group.median():.0f}, spectra/query median {d.n_spec.median():.0f}",
              flush=True)  # fmt: skip
        d.to_parquet(f"build/eval_sheetnet_{split}.parquet")


if __name__ == "__main__":
    main()

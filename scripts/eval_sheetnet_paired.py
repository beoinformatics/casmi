"""Paired gate: SheetNet vs the Dcut model on identical queries and candidates (8 Dec).

Queries and their spectra: the 026r validation cache (artifacts/cache/rk_026r_windows, 540
queries with the answer in the window; np_tune, np_holdout, nplib_holdout), spectra re-drawn
exactly as that run drew them (scripts/box_profile.query_rows). Candidates: the cached window
rows with the answer's formula (the window's top 64 by the 026r pipeline score, so the set is
selected by Dcut and slightly favours it). Scores: Dcut alone = cached ``sim1``; SheetNet =
casmi.models.sheet_scorer.SheetScorer.score_many on the same rows; the z-sum of both as an
added term (weight 1, as the pipeline's rescore rule). Within-formula MRR (0-1, higher is
better) per split, with the paired difference and a 95 % bootstrap interval.

    python scripts/eval_sheetnet_paired.py --model artifacts/models/sheetnet_v0/model.pt
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "scripts")
from box_profile import query_rows  # noqa: E402

from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.models.sheet_scorer import SheetScorer  # noqa: E402


def rr(scores: np.ndarray, ans: np.ndarray) -> float:
    s = np.where(np.isfinite(scores), scores, -np.inf)
    a = int(np.flatnonzero(ans)[0])
    rank = 1 + int((s > s[a]).sum())
    return 1.0 / rank if rank <= 25 else 0.0


def z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    out = np.zeros_like(v)
    if ok.sum() > 1 and v[ok].std() > 0:
        out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return out


def boot(d: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--sheets", default="artifacts/sheets")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--save-scores", default="", help="per-candidate raw scores (blend sweeps, ensembles)")
    ap.add_argument("--query-rows", default="")
    ap.add_argument("--save-query-rows", default="")
    a = ap.parse_args()
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet",
                        columns=["qid", "split", "ik14", "formula", "sim1", "is_answer"])  # fmt: skip
    w = w.drop_duplicates(["qid", "ik14"])
    ans = w[w.is_answer].drop_duplicates("qid").set_index("qid").formula
    w = w[w.qid.isin(ans.index)]
    w = w[w.formula.to_numpy() == ans.reindex(w.qid).to_numpy()]  # same formula as the answer
    qids = list(dict.fromkeys(w.qid))
    if a.limit:
        qids = qids[: a.limit]
    if a.query_rows:  # precomputed {qid: (library rows, adducts)} (runs without train.parquet)
        t = pd.read_parquet(a.query_rows)
        qr = {q: (np.asarray(r, np.int64), list(ad)) for q, r, ad in zip(t.qid, t.rows, t.adducts, strict=True)}
    else:
        qr = query_rows(set(qids))
    if a.save_query_rows:
        pd.DataFrame({"qid": list(qr), "rows": [list(map(int, v[0])) for v in qr.values()],
                      "adducts": [list(v[1]) for v in qr.values()]}).to_parquet(a.save_query_rows)
        print(f"saved query rows -> {a.save_query_rows}")
        return
    lib = SpectralLibrary("artifacts/library")
    sc = SheetScorer(a.model, a.sheets, device=a.device)
    db = pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                       filters=[("ik14", "in", sorted(set(w.ik14)))]).to_pandas()  # fmt: skip
    smi = dict(zip(db.ik14, db.smiles, strict=True))
    print(f"aggregation {sc.agg}; queries {len(qids)}; spectra re-drawn {len(qr)}", flush=True)
    rows, cand, t0 = [], [], time.time()
    for n, q in enumerate(qids):
        g = w[w.qid == q]
        if q not in qr or len(g) < 2:
            continue
        r, adducts = qr[q]
        specs = []
        for row, ad in zip(r, adducts, strict=True):
            mz, it = lib.spectrum(int(row))
            sign = 1.0 if str(ad).endswith("+") else -1.0
            specs.append((mz, it, float(lib.meta.precursor_mz.iat[int(row)]), sign, np.nan))
        sc.adducts = list(adducts)
        # score by ik14 through the table (SMILES only for structures without a sheet)
        keys = [smi.get(k, "") for k in g.ik14]
        s_sheet = sc.score_many_ik(list(g.ik14), keys, specs)
        isa = g.is_answer.to_numpy()
        s_dcut = g.sim1.to_numpy(float)
        cand.append(pd.DataFrame({"qid": q, "split": g.split.iloc[0], "ik14": g.ik14.to_numpy(),
                                  "dcut": s_dcut, "sheet": s_sheet, "is_answer": isa}))
        rows.append({"qid": q, "split": g.split.iloc[0], "group": len(g),
                     "dcut": rr(s_dcut, isa), "sheet": rr(s_sheet, isa),
                     "dcut+sheet": rr(z(s_dcut) + z(s_sheet), isa),
                     "sheet_ok": float(np.isfinite(s_sheet).mean())})  # fmt: skip
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(qids)} ({(time.time() - t0) / (n + 1):.1f} s/query)", flush=True)
    d = pd.DataFrame(rows)
    if a.out:
        d.to_parquet(a.out)
    if a.save_scores:
        pd.concat(cand).to_parquet(a.save_scores)
    print(f"\nwithin-formula MRR (0-1, higher better), same queries and candidates; median group "
          f"{d.group.median():.0f}; candidates with a SheetNet score {d.sheet_ok.mean():.3f}")
    for split, h in [*d.groupby("split"), ("holdouts", d[d.split != "np_tune"])]:
        line = f"  {split:14s} n {len(h):3d} | Dcut {h.dcut.mean():.3f} | SheetNet {h.sheet.mean():.3f}"
        for col in ("sheet", "dcut+sheet"):
            diff = (h[col] - h.dcut).to_numpy()
            lo, hi = boot(diff)
            line += f" | {col} - Dcut {diff.mean():+.3f} [{lo:+.3f}..{hi:+.3f}]"
        print(line, flush=True)


if __name__ == "__main__":
    main()

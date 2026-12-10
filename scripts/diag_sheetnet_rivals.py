"""Why does SheetNet reach 0.7+ on its training monitor but ~0.22 on the paired gate? (8 Dec)

Same validation queries and spectra as scripts/eval_sheetnet_paired.py; three rival sets per
query, each scored by SheetNet (and Dcut where its cached score exists):
  random8   answer + 8 random same-formula structures of the main pool with a sheet
            (the training monitor's kind of rivals)
  window8   answer + 8 random rows of the cached window (Dcut's top-64 same-formula candidates)
  window    answer + the whole cached same-formula window (the paired gate)
MRR (0-1, higher is better) per set; random-order MRR for reference. If SheetNet is high on
random8 and low on window8, the gap is rival hardness; low everywhere means the gate path or the
transfer to validation compounds fails.

    python scripts/diag_sheetnet_rivals.py --model M --sheets S --query-rows build/query_rows_paired.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.candidates.library import SpectralLibrary
from casmi.models.sheet_scorer import SheetScorer


def rr(scores, a: int = 0) -> float:
    s = np.where(np.isfinite(scores), scores, -np.inf)
    rank = 1 + int((s > s[a]).sum())
    return 1.0 / rank if rank <= 25 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--query-rows", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-window", action="store_true", help="also score the whole window (slow; = the paired gate)")
    ap.add_argument("--holdouts-only", action="store_true")
    ap.add_argument("--blank", action="store_true", help="precursor-only spectra (structure-prior control)")
    ap.add_argument("--out", default="", help="report file (pod runs)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet",
                        columns=["qid", "split", "ik14", "formula", "sim1", "is_answer"]).drop_duplicates(["qid", "ik14"])  # fmt: skip
    ans = w[w.is_answer].drop_duplicates("qid").set_index("qid")
    w = w[w.qid.isin(ans.index)]
    w = w[w.formula.to_numpy() == ans.formula.reindex(w.qid).to_numpy()]
    t = pd.read_parquet(a.query_rows)
    qr = {q: (np.asarray(r, np.int64), list(ad)) for q, r, ad in zip(t.qid, t.rows, t.adducts, strict=True)}
    sc = SheetScorer(a.model, a.sheets, device=a.device)
    lib = SpectralLibrary("artifacts/library")
    db = pq.read_table("artifacts/db_np/candidates.parquet", columns=["ik14", "formula"]).to_pandas()
    db = db[db.ik14.isin(sc.store.index)]
    pool = db.groupby("formula").ik14.apply(np.array).to_dict()
    rows = []
    qids = [q for q in dict.fromkeys(w.qid) if q in qr]
    if a.holdouts_only:
        qids = [q for q in qids if w.split[w.qid == q].iloc[0] != "np_tune"]
    if a.limit:
        qids = qids[: a.limit]
    for n, q in enumerate(qids):
        g = w[w.qid == q]
        aik = ans.ik14[q]
        r, adducts = qr[q]
        specs = []
        for row, ad in zip(r, adducts, strict=True):
            mz, it = lib.spectrum(int(row))
            if a.blank:  # control: no fragments, only the precursor (the model sees the mass)
                prec = float(lib.meta.precursor_mz.iat[int(row)])
                mz, it = np.array([prec], np.float32), np.array([1.0], np.float32)
            specs.append((mz, it, float(lib.meta.precursor_mz.iat[int(row)]),
                          1.0 if str(ad).endswith("+") else -1.0, np.nan))  # fmt: skip
        sc.adducts = list(adducts)
        res = {"qid": q, "split": g.split.iloc[0]}
        # random8: same-formula pool structures with a sheet
        cand = [x for x in pool.get(ans.formula[q], []) if x != aik]
        if len(cand) >= 2:
            pick = list(rng.choice(cand, size=min(8, len(cand)), replace=False))
            s = sc.score_many_ik([aik, *pick], [""] * (1 + len(pick)), specs)
            res["random8"] = rr(s)
            res["random8_n"] = 1 + len(pick)
        # window8 / window: the cached window (Dcut's top-64 same-formula rows)
        others = g[g.ik14 != aik]
        if len(others) >= 2:
            sub = others.sample(n=min(8, len(others)), random_state=n)
            iks = [aik, *sub.ik14]
            s = sc.score_many_ik(iks, [""] * len(iks), specs)
            res["window8"] = rr(s)
            res["window8_dcut"] = rr(np.array([ans.sim1[q], *sub.sim1.to_numpy(float)]))
            iks = [aik, *others.ik14]
            s = sc.score_many_ik(iks, [""] * len(iks), specs) if a.full_window else np.full(len(iks), np.nan)
            res["window"] = rr(s) if a.full_window else np.nan
            res["window_dcut"] = rr(np.array([ans.sim1[q], *others.sim1.to_numpy(float)]))
            res["window_n"] = len(iks)
        rows.append(res)
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(qids)}", flush=True)
    d = pd.DataFrame(rows)
    h = d[d.split != "np_tune"]

    def rnd(k):
        k = np.asarray(k, float)
        return float(np.mean([np.mean([1.0 / r for r in range(1, int(x) + 1)]) for x in k if x > 0]))

    rep = []

    def say(*x):
        rep.append(" ".join(map(str, x)))
        print(*x, flush=True)

    say("\nMRR (0-1, higher better), holdout queries; random-order reference in brackets")
    say(f"  random8  n {h.random8.notna().sum():3d}: SheetNet {h.random8.mean():.3f} "
          f"[random {rnd(h.random8_n.dropna()):.3f}]")
    say(f"  window8  n {h.window8.notna().sum():3d}: SheetNet {h.window8.mean():.3f}, Dcut "
          f"{h.window8_dcut.mean():.3f} [random {rnd([9] * int(h.window8.notna().sum())):.3f}]")
    say(f"  window   n {h.window.notna().sum():3d}: SheetNet {h.window.mean():.3f}, Dcut "
          f"{h.window_dcut.mean():.3f} [random {rnd(h.window_n.dropna()):.3f}]")
    for split, s in h.groupby("split"):
        say(f"  {split}: random8 {s.random8.mean():.3f} | window8 {s.window8.mean():.3f} "
              f"(Dcut {s.window8_dcut.mean():.3f}) | window {s.window.mean():.3f} (Dcut {s.window_dcut.mean():.3f})")
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(rep) + "\n")
    print("done in 0 min", flush=True)


if __name__ == "__main__":
    main()

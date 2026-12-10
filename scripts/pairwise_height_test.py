"""Height-aware pairwise test (10 Dec, user): does the candidate whose cheap explanations sit on
the TALL peaks win? Same pairs, fragments and costs as scripts/pairwise_cost_test.py. Per
candidate and spectrum (all peaks):

  predicted height  s_i proportional to exp(-cost_i / T) (unexplained peaks: cost = cap)
  rank score        Spearman correlation between -cost_i and observed intensity (T-free)
  likelihood score  sum_i w_i log s_i, w = observed intensity shares (cross-entropy), T 1 and 3

Pair: truth better if its score exceeds the rival's (summed over the query's spectra).

    python scripts/pairwise_height_test.py --depth 2
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

sys.path.insert(0, "scripts")
from pairwise_cost_test import frag_costs, peak_costs  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def scores(cost, it, cap):
    w = it / it.sum()
    out = {}
    out["rank"] = spearmanr(-cost, it).correlation if np.ptp(cost) > 0 else 0.0
    for T in (1.0, 3.0):
        lg = -cost / T
        lg = lg - lg.max()
        ls = lg - np.log(np.exp(lg).sum())
        out[f"ll_T{T:g}"] = float((w * ls).sum())
    out["explained_int"] = float(w[cost < cap].sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--h-pen", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--timeout", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_parquet("build/frag_indistinguishable_p0.parquet")
    d["group"] = np.where(~d.lost, "Tally wins", np.where((d.truth_only <= 0.02) & (d.rival_only <= 0.02),
                          "loss, mutual tie", np.where(d.truth_only <= 0.02, "loss, rival has unique evidence", "loss, fixable")))  # fmt: skip
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", sorted(set(d.truth) | set(d.rival)))]).to_pandas().itertuples(index=False))  # fmt: skip
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    cache, rows = {}, []
    for i, r in enumerate(d.itertuples()):
        fc = {}
        for side, ik in (("t", r.truth), ("r", r.rival)):
            if ik not in cache:
                m = Chem.MolFromSmiles(smi.get(ik, ""))
                cache[ik] = frag_costs(m, bar, a.depth, a.timeout) if m is not None else None
            fc[side] = cache[ik]
        if fc["t"] is None or fc["r"] is None:
            continue
        acc = {"t": {}, "r": {}}
        for row, ad in zip(qr.rows[r.qid], qr.adducts[r.qid], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(mz) < 3:
                continue
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            for side in ("t", "r"):
                s = scores(peak_costs(n, *fc[side], a.h_pen, a.cap), it, a.cap)
                for k, v in s.items():
                    acc[side][k] = acc[side].get(k, 0.0) + (0.0 if not np.isfinite(v) else v)
        if not acc["t"]:
            continue
        rows.append({"qid": r.qid, "split": r.split, "group": r.group,
                     **{f"{k}_better": acc["t"][k] > acc["r"][k] for k in ("rank", "ll_T1", "ll_T3")},
                     **{f"{k}_tie": acc["t"][k] == acc["r"][k] for k in ("rank",)},
                     "expl_t": acc["t"]["explained_int"], "expl_r": acc["r"]["explained_int"]})  # fmt: skip
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(d)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(f"build/pairwise_height_d{a.depth}.parquet")
    print(f"\ndepth {a.depth}; queries {len(R)}. Share where the TRUTH's predicted heights fit the observed ones better "
          "than the rival's (> 50 % = signal):")
    print(R.groupby("group").agg(n=("qid", "size"), rank_corr=("rank_better", "mean"), loglik_T1=("ll_T1_better", "mean"),
                                 loglik_T3=("ll_T3_better", "mean")).round(3).to_string())  # fmt: skip
    L = R[R.group != "Tally wins"]
    print("\nlosses by split:")
    print(L.groupby("split").agg(n=("qid", "size"), rank_corr=("rank_better", "mean"),
                                 loglik_T3=("ll_T3_better", "mean")).round(3).to_string())  # fmt: skip
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

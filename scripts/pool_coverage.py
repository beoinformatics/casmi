"""Which candidate pool? Coverage of test-like answers vs the number of wrong candidates.

Test-like answers: the 250 enveda-np-examples structures (np_tune + np_holdout; same organisers,
timsTOF, natural products). They are in train, so train membership is ignored for them, as for a
class-2 test molecule (no public spectra = not in train). For each pool: share of answers it
contains (higher better) and the median number of other candidates within +-10 ppm of the answer
(lower better).

Pools (cumulative unions, PubChem flags from artifacts/db_full):
  T+C       train + COCONUT (shipped since 026a)
  + NPdep   PubChem compounds deposited by an NP/metabolite database (dep_np)
  + PMID>=k PubChem compounds with >= k literature references
  all PubChem

    python scripts/pool_coverage.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DB = "artifacts/db_full/candidates.parquet"
META = "artifacts/db_full/cid_meta.parquet"


def main() -> None:
    st = pd.read_parquet("artifacts/splits/structures.parquet")
    ans = set(st[st.split.isin(["np_tune", "np_holdout"])].ik14)
    a, b = pq.ParquetFile(DB), pq.ParquetFile(META)
    parts = []
    for i in range(a.num_row_groups):
        x = a.read_row_group(i, columns=["ik14", "mass", "n_pmid", "in_pubchem", "in_coconut",
                                         "in_train"]).to_pandas()  # fmt: skip
        x["dep_np"] = np.asarray(b.read_row_group(i, columns=["dep_np"])["dep_np"]).astype(bool)
        x["is_ans"] = x.ik14.isin(ans)
        x = x[x.in_train | x.in_coconut | x.dep_np | (x.n_pmid >= 1) | x.is_ans]
        parts.append(x)  # (all-PubChem windows are counted separately below)
    d = pd.concat(parts, ignore_index=True)
    d = d.sort_values("mass").reset_index(drop=True)
    A = d[d.is_ans].drop_duplicates("ik14")
    print(f"answers found in DB: {len(A)} of {len(ans)}")
    pools = {
        "T+C (shipped)": d.in_train | d.in_coconut,
        "+ NPdep": d.in_train | d.in_coconut | d.dep_np,
        "+ NPdep + PMID>=5": d.in_train | d.in_coconut | d.dep_np | (d.n_pmid >= 5),
        "+ NPdep + PMID>=1": d.in_train | d.in_coconut | d.dep_np | (d.n_pmid >= 1),
    }
    # answers count as members only through a non-train source (class-2 view)
    src = {
        "T+C (shipped)": A.in_coconut,
        "+ NPdep": A.in_coconut | A.dep_np,
        "+ NPdep + PMID>=5": A.in_coconut | A.dep_np | (A.n_pmid >= 5),
        "+ NPdep + PMID>=1": A.in_coconut | A.dep_np | (A.n_pmid >= 1),
    }
    m = d.mass.to_numpy()
    rows = []
    for name, keep in pools.items():
        mk = m[keep.to_numpy()]
        win = []
        for am in A.mass:
            lo, hi = np.searchsorted(mk, [am * (1 - 1e-5), am * (1 + 1e-5)])
            win.append(hi - lo)
        win = np.array(win)
        cov = src[name].to_numpy()
        rows.append({"pool": name, "structures": int(keep.sum()), "answers_covered": cov.mean(),
                     "median_window": float(np.median(win)), "p90_window": float(np.percentile(win, 90)),
                     "median_window_covered": float(np.median(win[cov]))})  # fmt: skip
    # all of PubChem: windows from the full table, streamed
    full_m = np.sort(np.concatenate([a.read_row_group(i, columns=["mass"])["mass"].to_numpy()
                                     for i in range(a.num_row_groups)]))  # fmt: skip
    win = np.array([np.diff(np.searchsorted(full_m, [am * (1 - 1e-5), am * (1 + 1e-5)]))[0]
                    for am in A.mass])  # fmt: skip
    cov = (A.in_coconut | A.in_pubchem).to_numpy()
    rows.append({"pool": "all PubChem + C", "structures": len(full_m), "answers_covered": cov.mean(),
                 "median_window": float(np.median(win)), "p90_window": float(np.percentile(win, 90)),
                 "median_window_covered": float(np.median(win[cov]))})  # fmt: skip
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("answers_covered: share of the 250 np-examples answers in the pool via a non-train source"
          " (higher better); window: candidates within +-10 ppm of the answer (lower better)")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    miss = A[~(A.in_coconut | A.dep_np | (A.n_pmid >= 1))]
    print(f"\nnot in COCONUT / NPdep / PMID>=1: {len(miss)}; of those in PubChem at all: "
          f"{int(miss.in_pubchem.sum())}")
    A.to_parquet("build/pool_coverage_answers.parquet", index=False)


if __name__ == "__main__":
    main()

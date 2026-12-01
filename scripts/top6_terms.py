"""Per-term view of the np-h c1 cases where the public stack has #1 and 026r has the answer at
ranks 2-6, using the cached 026r windows (rk_026r_windows; only cases where the cache shows the same
rank 2-6 picture). For each case: the candidate that beats the answer (cache #1), and per term
(Dcut sim1, Dphys sim2, Learned Physics phys, formula-word fw, prior, final) whether the term ranks
the answer above that beater, plus the within-window rank of the answer under each term alone
(rank 1 = best, lower better). (2026-11-29, diagnostic)

    python scripts/top6_terms.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TERMS = ["sim1", "sim2", "phys", "fw", "prior", "final"]


def main() -> None:
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    a = pd.read_csv("artifacts/np_h/answers.csv")
    d = pd.read_csv("build/ref_vs_ours_np_h_c1.csv")
    sel = d[(d.ref == 1) & (d.ours < 1) & (d.ours >= 1 / 6 - 1e-9)]
    m = a[a.molecule_id.isin(sel.molecule_id)].merge(
        w[w.is_answer][["ik14", "qid"]], on="ik14").drop_duplicates("molecule_id")  # fmt: skip
    m = m.merge(d[["molecule_id", "stratum", "best_cos"]], on="molecule_id")
    rows = []
    for _, r in m.iterrows():
        g = w[w.qid == r.qid].sort_values("final", ascending=False).reset_index(drop=True)
        k = int(g.index[g.is_answer][0])
        if not 1 <= k <= 5:
            continue
        ans, top = g.loc[k], g.loc[0]
        row = {"molecule_id": r.molecule_id, "stratum": r.stratum, "rank": k + 1,
               "same_formula": ans.formula == top.formula, "n_win": len(g)}  # fmt: skip
        for t in TERMS:
            v = g[t].to_numpy(float)
            ok = np.isfinite([ans[t], top[t]]).all()
            row[f"{t}_wins"] = bool(ans[t] > top[t]) if ok else None
            row[f"{t}_rank"] = int((v > ans[t]).sum() + 1) if np.isfinite(ans[t]) else None
        rows.append(row)
    x = pd.DataFrame(rows)
    rk = x["rank"].value_counts().sort_index().to_dict()
    print(f"{len(x)} cases; answer rank in 026r cache {rk}; "
          f"same formula as the #1 candidate: {x.same_formula.sum()}")  # fmt: skip
    print("\nper term: share of cases where the term alone puts the answer above the #1 candidate; "
          "median rank of the answer under the term alone (lower better)")
    print(pd.DataFrame({t: {"answer above #1": x[f"{t}_wins"].dropna().mean(),
                            "n": x[f"{t}_wins"].notna().sum(),
                            "median rank alone": x[f"{t}_rank"].median()}
                        for t in TERMS}).round(2).to_string())  # fmt: skip
    print("\nby stratum (share answer above #1):")
    print(x.groupby("stratum")[[f"{t}_wins" for t in TERMS]].mean().round(2).assign(
        n=x.groupby("stratum").size()).to_string())  # fmt: skip
    x.to_csv("build/top6_terms.csv", index=False)


if __name__ == "__main__":
    main()

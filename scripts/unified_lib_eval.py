"""Unified library term: library similarity below the hit threshold as a ranking term (2026-11-28).

Today (026r) a structure whose library score (mean over query spectra of the best same-mode cosine)
is >= 0.7 takes a slot ahead of the window; below 0.7 the library score is unused. Here it becomes a
window term in the leak-free form of the cross-polarity term (xpol_window_eval2.py):
u_lib = (L - median_wrong) / sd_wrong over WRONG window candidates with references, 0 without
references, score = final + w * std(final) * u_lib. Optionally + the cross-polarity term (x_cos from
artifacts/cache/xpol_window_cands.parquet, 028d form: center 0.076, scale 0.186, w 1).

Final list as in learned.rank: hits >= 0.7 by library score, then the window by score.
Conditions:
  c1      as cached (answer's same-mode references kept, query rows excluded)
  c2-sim  answer's library scores removed (no hit slot, u_lib = 0, x = NaN): what the term costs
          when the answer has no public spectra
Control: has-reference indicator (leak check: every validation answer has public spectra).

Metrics: answer's final rank, top-1 / MRR@25 (shares 0-1, higher better).

    python scripts/unified_lib_eval.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HIT = 0.7
WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def lib_scores() -> pd.DataFrame:
    lc = pd.read_parquet("artifacts/cache/c1_026r_lib.parquet")
    per = lc.groupby(["qid", "ik14", "spec"]).cos.max().groupby(["qid", "ik14"]).mean()
    return per.rename("L").reset_index()


def final_rank(ik: np.ndarray, score: np.ndarray, L: np.ndarray, ans: np.ndarray) -> int:
    hit = np.isfinite(L) & (L >= HIT)
    order = list(np.flatnonzero(hit)[np.argsort(-L[hit], kind="stable")])
    order += [i for i in np.argsort(-score, kind="stable") if not hit[i]]
    seen, r = set(), 0
    for i in order:
        if ik[i] in seen:
            continue
        seen.add(ik[i])
        r += 1
        if ans[i]:
            return r
    return 10_000


def main() -> None:
    w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid", "ik14"])
    qi = pd.read_parquet("artifacts/cache/c1_026r_qinfo.parquet").set_index("qid")
    L = lib_scores()
    w = w.merge(L, on=["qid", "ik14"], how="left")
    x = pd.read_parquet("artifacts/cache/xpol_window_cands.parquet")[["qid", "ik14", "x_cos"]]
    w = w.merge(x, on=["qid", "ik14"], how="left")
    w = w[w.qid.isin(set(w[w.is_answer].qid))]
    key = ["qid", "ik14"]
    n_lib_only = (~L.set_index(key).index.isin(w.set_index(key).index)).sum()
    print(f"{w.qid.nunique()} queries; library-scored structures not in the window: {n_lib_only}")

    wrong = w.L.notna() & ~w.is_answer & (w.L < HIT)
    med, sd = w.loc[wrong, "L"].median(), w.loc[wrong, "L"].std()
    print(f"wrong window candidates with refs (L < {HIT}): median {med:.3f}, sd {sd:.3f}, "
          f"n {int(wrong.sum())}; answer median L {w.loc[w.is_answer, 'L'].median():.3f}")  # noqa: E501
    w["u_lib"] = ((w.L - med) / sd).fillna(0.0)
    w["u_x"] = ((w.x_cos - 0.076) / 0.186).fillna(0.0)
    w["has"] = w.L.notna().astype(float)

    rows, check = [], []
    for cond in ("c1", "c2-sim"):
        for q, g in w.groupby("qid"):
            ans = g.is_answer.to_numpy()
            ik, f = g.ik14.to_numpy(), g.final.to_numpy(float)
            Lq, ul, ux = g.L.to_numpy(float), g.u_lib.to_numpy(), g.u_x.to_numpy()
            has = g.has.to_numpy()
            if cond == "c2-sim":
                Lq, ul, ux, has = Lq.copy(), ul.copy(), ux.copy(), has.copy()
                Lq[ans], ul[ans], ux[ans], has[ans] = np.nan, 0.0, 0.0, 0.0
            s = f.std() if f.std() > 0 else 1.0
            best = np.nanmax(Lq) if np.isfinite(Lq).any() else np.nan
            grp = "refs < 0.7" if np.isfinite(best) else "no refs"
            grp = "hit >= 0.7" if best >= HIT else grp
            var = [("today", 0.0, 0 * f), ("xpol (028d)", 1.0, ux)]
            var += [("lib", wt, ul) for wt in WEIGHTS]
            var += [("lib + xpol", wt, ul + ux / wt) for wt in WEIGHTS]  # xpol stays at w 1
            var += [("has-ref control", wt, has) for wt in (0.5, 1.0)]
            for v, wt, uu in var:
                rk = final_rank(ik, f + wt * s * uu, Lq, ans)
                rows.append({"cond": cond, "split": g.split.iloc[0], "grp": grp, "v": f"{v} w{wt}",
                             "top1": rk == 1, "mrr": 1 / rk if rk <= 25 else 0.0})  # fmt: skip
                if cond == "c1" and v == "today" and q in qi.index:
                    check.append(rk == qi.loc[q, "rank"])
    print(f"today's final rank reproduced for {np.mean(check):.1%} of queries")
    r = pd.DataFrame(rows)
    base = r[r.v == "today w0.0"].groupby(["cond", "split", "grp"]).size()
    print("\nanswer's final rank; shares 0-1, higher better")
    for keys in (["cond", "split", "v"], ["cond", "grp", "v"]):
        t = r.groupby(keys, sort=False)[["top1", "mrr"]].mean()
        t["n"] = r.groupby(keys, sort=False).size()
        print(t.round(3).to_string(), "\n")
    print(base.to_string())


if __name__ == "__main__":
    main()

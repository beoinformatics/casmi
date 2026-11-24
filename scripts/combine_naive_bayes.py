"""Model combination: z-score sum (as shipped) vs naive Bayes (user, 2026-11-24).

Naive Bayes: per query, sum over models of log_softmax(score) over the candidates, i.e.
log P(candidate is the truth | model), assuming the models are independent given the truth.
Parameter-free: LP and FW scores are log-likelihoods of the measured spectrum (their
log-softmax is the posterior with a flat prior); Dcut's score is the logit of the listwise
softmax it was trained with. z-sums standardise each model per query and so drop how
confident a model is in that query; naive Bayes keeps it.

Within-formula MRR (0-1, higher is better) on the gate files, with paired 95 % intervals.
Exploratory on the holdout: no weights or temperatures are fitted here.

    python scripts/combine_naive_bayes.py --fw build/fw_gate_v2final.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def rr(s, a):
    s = np.nan_to_num(np.asarray(s, float), nan=-np.inf)
    t = s[a].max()
    gt, eq = int((s > t).sum()), int((s == t).sum()) - 1
    return float(np.mean(1 / np.arange(gt + 1, gt + eq + 2)))


def z(x):
    x = x.astype(float)
    sd = x.std()
    return ((x - x.mean()) / (sd if sd and np.isfinite(sd) else 1.0)).fillna(-3.0)


def lsm(x):
    x = x.astype(float).fillna(x.min() - 10 if np.isfinite(x.min()) else -50)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", default="build/fw_gate_v2final.parquet")
    a = ap.parse_args()
    w = pd.read_parquet(
        "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
    )
    lp = pd.read_parquet("build/gate_w256s.parquet", columns=["qid", "ik14", "skipped", "curve_ll"])
    lp = lp[~lp.skipped.astype(bool)].rename(columns={"curve_ll": "LP"})[["qid", "ik14", "LP"]]
    fw = pd.read_parquet(a.fw).rename(columns={"fw_ll": "FW"})
    w = w.merge(lp, on=["qid", "ik14"]).merge(fw, on=["qid", "ik14"])
    for m in ("D", "Dphys", "Dcut"):
        p = pd.read_parquet(f"artifacts/cmp/peakatom_{m}.parquet", columns=["qid", "ik14", "sim"])
        w = w.merge(
            p.drop_duplicates(["qid", "ik14"]).rename(columns={"sim": m}),
            on=["qid", "ik14"],
            how="left",
        )
    w = w[
        w.groupby("qid").is_answer.transform("any") & ~w.groupby("qid").is_answer.transform("all")
    ]
    g = w.groupby("qid")
    for m in ("LP", "FW", "D", "Dphys", "Dcut"):
        w[f"z{m}"] = g[m].transform(z)
        w[f"p{m}"] = g[m].transform(lsm)
    combos = {
        "z: D + Dphys + LP (shipped)": ["zD", "zDphys", "zLP"],
        "z: Dcut + LP": ["zDcut", "zLP"],
        "z: Dcut + LP + FW": ["zDcut", "zLP", "zFW"],
        "NB: Dcut + LP": ["pDcut", "pLP"],
        "NB: Dcut + LP + FW": ["pDcut", "pLP", "pFW"],
        "NB: D + Dphys + LP": ["pD", "pDphys", "pLP"],
        "NB: LP + FW": ["pLP", "pFW"],
    }
    rows = []
    for qid, x in w.groupby("qid"):
        ans = x.is_answer.to_numpy()
        rows.append(
            {
                "qid": qid,
                "split": x.split.iloc[0],
                **{k: rr(x[c].sum(1).to_numpy(), ans) for k, c in combos.items()},
            }
        )
    r = pd.DataFrame(rows)
    names = list(combos)
    t = pd.concat(
        [r[names].mean().rename("all")]
        + [v[names].mean().rename(n) for n, v in r.groupby("split")],
        axis=1,
    )
    print(f"within-formula MRR (0-1, higher is better); {len(r)} queries")
    print(t.round(3).to_string())
    rng = np.random.default_rng(0)
    for new, ref in [
        ("NB: Dcut + LP", "z: Dcut + LP"),
        ("NB: Dcut + LP + FW", "z: Dcut + LP"),
        ("NB: Dcut + LP + FW", "NB: Dcut + LP"),
        ("NB: D + Dphys + LP", "z: D + Dphys + LP (shipped)"),
    ]:
        d = (r[new] - r[ref]).to_numpy()
        lo, hi = np.percentile(d[rng.integers(0, len(d), (2000, len(d)))].mean(1), [2.5, 97.5])
        print(f"  {new}  -  {ref}: {d.mean():+.3f} ({lo:+.3f}..{hi:+.3f})")


if __name__ == "__main__":
    main()

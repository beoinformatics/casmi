"""One long table from the score cache (artifacts/cache/c1_026r_*): one row per
(query, query spectrum, candidate structure, evidence source), so every analysis is a groupby.

Columns:
  qid, split, spec (query spectrum index), q_mode, q_adduct, q_ce, q_npeaks, q_floor,
  ik14 (candidate), is_answer, formula, source, score, plus for library rows the reference's
  lib_row, ref_src, ref_adduct, ref_ce, ref_instrument.
Sources: library (one row per reference spectrum: its cosine), lp / fw (Learned Physics /
formula-word log-likelihood of that query spectrum), and per-query model scores with spec = -1:
dcut, dphys (merged query), zsum (the LB stack's order score).

    python scripts/long_table.py [--partial] -> artifacts/cache/c1_026r_long.parquet
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def build(prefix: str, partial: bool) -> pd.DataFrame:
    sfx = ".partial.parquet" if partial else ".parquet"
    w = pd.read_parquet(prefix + "_windows" + sfx).drop_duplicates(["qid", "ik14"])
    lib = pd.read_parquet(prefix + "_lib" + sfx)
    meta = w.groupby("qid").spec_meta.first().map(json.loads)
    sm = pd.DataFrame(
        [{"qid": q, "spec": j, "q_mode": m["modes"][j], "q_adduct": m["adducts"][j],
          "q_ce": (m["ces"] or [np.nan] * len(m["modes"]))[j], "q_npeaks": m["n_peaks"][j],
          "q_floor": m["floor_share"][j]} for q, m in meta.items() for j in range(len(m["modes"]))]
    )  # fmt: skip
    base = w[["qid", "split", "ik14", "is_answer", "formula"]]
    parts = []
    # library: one row per (query spectrum, reference spectrum)
    lb = lib.rename(columns={"cos": "score", "src": "ref_src", "adduct": "ref_adduct",
                             "ce": "ref_ce", "instrument": "ref_instrument"})  # fmt: skip
    lb = lb.drop(columns=["split"]).merge(base, on=["qid", "ik14"], how="left")
    ans = w[w.is_answer].groupby("qid").ik14.apply(set)
    lb["is_answer"] = [k in ans.get(q, set()) for q, k in zip(lb.qid, lb.ik14, strict=True)]
    lb["split"] = lb.qid.map(w.groupby("qid").split.first())
    parts.append(lb.assign(source="library"))
    # per-spectrum rescorers
    for col, src in (("phys_each", "lp"), ("fw_each", "fw")):
        if col not in w:
            continue
        x = w[["qid", "split", "ik14", "is_answer", "formula", col]].dropna(subset=[col])
        x = x.explode(col).rename(columns={col: "score"})
        x["spec"] = x.groupby(["qid", "ik14"]).cumcount()
        parts.append(x.assign(source=src, score=x.score.astype(float)))
    # per-query model scores
    for col, src in (("sim1", "dcut"), ("sim2", "dphys"), ("sim", "zsum")):
        parts.append(base.assign(source=src, spec=-1, score=w[col].to_numpy(float)))
    out = pd.concat(parts, ignore_index=True)
    return out.merge(sm, on=["qid", "spec"], how="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="artifacts/cache/c1_026r")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    t = build(a.prefix, a.partial)
    t.to_parquet(a.prefix + "_long.parquet", index=False)
    print(f"{len(t):,} rows, {t.qid.nunique()} queries -> {a.prefix}_long.parquet")
    print(t.groupby("source").size().to_string())


if __name__ == "__main__":
    main()

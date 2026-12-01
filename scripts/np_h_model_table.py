"""Stored per-query validation results of earlier models, re-weighted towards np-h (2026-11-28).

Two kinds of stored per-candidate scores on the np-h queries (np_holdout 125 + nplib 300):
  window  artifacts/cmp/<model>.parquet: c2 windows (answer without references, full DB window,
          424 queries), column `sim` = the model's score -> answer's rank in the window
  formula build/gate_*.parquet (curve_ll, Learned Physics variants) and build/fw_gate_*.parquet
          (fw_ll, formula-word variants): within-formula isomer sets (398 queries) -> answer's
          rank among candidates with its formula
Per query: reciprocal rank (MRR@25, ties counted against). Columns: np, nplib, queries with any
negative spectrum, positive-only, and the np-h weighting by query features (not by outcomes):
negative and positive-only queries 50 / 50 (hidden test inferred >= 50 % negative), np and nplib
50 / 50 within each. MRR shares 0-1, higher better.

    python scripts/np_h_model_table.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = ["model_windows_gpu3", "model_windows", "dreams_emb", "dreams_ft3", "peakatom_A",
          "peakatom_B", "peakatom_C", "peakatom_v2", "peakatom_D", "peakatom_E", "peakatom_F",
          "peakatom_G", "peakatom_D2", "peakatom_Dsel", "peakatom_Dphys", "peakatom_Dcut",
          "peakatom_Dcut_np8", "peakatom_Dcut_d2", "peakatom_Dcut_d2_np8", "peakatom_Dcut_d2att",
          "peakatom_Dcut_d2att_np8", "peakatom_Dcut_d2att_np8b", "mergedz_sum", "mergedz_fz",
          "merged_final"]  # fmt: skip


def rr_of(g: pd.DataFrame, col: str) -> float:
    s, a = g[col].to_numpy(float), g.is_answer.to_numpy()
    if not a.any() or not np.isfinite(s[a]).any():
        return 0.0
    s = np.where(np.isfinite(s), s, -np.inf)
    rk = 1 + int((s[~a] >= s[a].max()).sum())
    return 1 / rk if rk <= 25 else 0.0


def table(per: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    d = per.merge(info, on="qid")
    out = {}
    for m, g in d.groupby("model", sort=False):
        r = {"n": len(g), "np": g[g.split == "np_holdout"].rr.mean(),
             "nplib": g[g.split == "nplib_holdout"].rr.mean(),
             "negative": g[g.neg].rr.mean(), "positive only": g[~g.neg].rr.mean()}  # fmt: skip
        cells = [g[(g.neg == n) & (g.split == s)].rr.mean()
                 for n in (True, False) for s in ("np_holdout", "nplib_holdout")]  # fmt: skip
        r["np-h weighted"] = float(np.nanmean(cells))
        out[m] = r
    return pd.DataFrame(out).T


def main() -> None:
    ans = pd.read_csv("artifacts/np_h/answers.csv")
    meta = pd.read_parquet("artifacts/np_h/test.parquet",
                           columns=["molecule_id", "ionization_mode"])  # fmt: skip
    neg = meta.groupby("molecule_id").ionization_mode.apply(lambda x: (x.astype(str) == "negative").any())  # noqa: E501
    info = ans[["molecule_id", "split"]].rename(columns={"molecule_id": "qid"})
    info["neg"] = info.qid.map(neg).fillna(False).astype(bool)

    rows = []
    base = None
    for m in WINDOW:
        f = Path(f"artifacts/cmp/{m}.parquet")
        if not f.exists():
            continue
        w = pd.read_parquet(f, columns=["qid", "ik14", "formula", "is_answer", "sim"])
        w = w.drop_duplicates(["qid", "ik14"])
        if base is None:
            base = w[["qid", "ik14", "formula", "is_answer"]]
        for q, g in w.groupby("qid"):
            rows.append({"model": m, "qid": q, "rr": rr_of(g, "sim")})
    win = table(pd.DataFrame(rows), info)

    rows = []
    for f in sorted(glob.glob("build/gate_*.parquet") + glob.glob("build/fw_gate_*.parquet")):
        if "partial" in f or "dev" in f or "smoke" in f:
            continue
        col = "fw_ll" if "fw_gate" in f else "curve_ll"
        g0 = pd.read_parquet(f)
        if col not in g0:
            continue
        g0 = g0[["qid", "ik14", col]].merge(base, on=["qid", "ik14"], how="inner")
        name = Path(f).stem
        for q, g in g0.groupby("qid"):
            fa = g.formula[g.is_answer]
            if not len(fa):
                continue
            iso = g[g.formula == fa.iloc[0]]
            if len(iso) >= 2:
                rows.append({"model": name, "qid": q, "rr": rr_of(iso, col)})
    frm = table(pd.DataFrame(rows), info)

    pd.set_option("display.width", 200)
    print("c2 window rank (model score alone), MRR@25, higher better")
    print(win.sort_values("np-h weighted", ascending=False).round(3).to_string())
    print("\nwithin-formula rank (LP curve_ll / formula-word fw_ll), MRR, higher better")
    print(frm.sort_values("np-h weighted", ascending=False).round(3).to_string())
    print(json.dumps({"negative share of np-h queries": round(float(info.neg.mean()), 3)}))


if __name__ == "__main__":
    main()

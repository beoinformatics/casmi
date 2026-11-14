"""Phase 0 exit check (a): reproduce train `precursor_error_ppm` from structure + adduct.

Findings (2026-11-14) that this script encodes:

* Most libraries store  |obs - theo'| / theo' * 1e6, where theo' = M + adduct atoms and the
  electron mass is **ignored**. That adds a ~+1.5 ppm bias (m_e / m/z) to the stored values.
* `enveda-np-examples` stores the signed, electron-correct error (obs - theo) / theo * 1e6.
* `[M+CH2O2-H]-` stored values are off by ~1 H mass (~2,000 ppm), i.e. the dataset's theo
  for formate is wrong. Our physics is checked independently: median(obs - M) must equal our offset.
* Rows with a stored |ppm| > JUNK_PPM have a precursor that doesn't fit the structure (bad
  labels). We exclude them from the pass rate and report how many there are.

A row passes if |ours - stored| <= rounding bound of the stored `precursor_mz`
(0.5 * 10^-decimals / theo * 1e6), plus a small float slack.

    python scripts/check_adducts.py --n 10000 --seed 0
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import chem

COLS = ["ingest_lib", "normalized_smiles", "adduct", "precursor_mz", "precursor_error_ppm"]
JUNK_PPM = 100.0
ELECTRON_CORRECT_LIBS = {"enveda-np-examples"}
FORMATE = "[M+CH2O2-H]-"


def load_sample(path: str, n: int, seed: int) -> pd.DataFrame:
    df = pq.read_table(path, columns=COLS).to_pandas()
    df = df[df.adduct.isin(chem.TEST_ADDUCTS) & df.precursor_error_ppm.notna()]
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def _decimals(x: float) -> int:
    s = f"{x:.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_sample(args.train, args.n, args.seed)
    df["M"] = df.normalized_smiles.map(chem.monoisotopic_mass)
    n_unparsable = int(df.M.isna().sum())
    df = df[df.M.notna()].copy()

    add = [chem.parse_adduct(a) for a in df.adduct]
    delta = np.array([a.delta for a in add])
    z = np.array([a.charge for a in add])
    obs, M = df.precursor_mz.to_numpy(), df.M.to_numpy()
    theo = M + delta - z * chem.ELECTRON_MASS  # physically correct (= chem.ion_mz)
    theo_noe = M + delta  # dataset convention

    ec = df.ingest_lib.isin(ELECTRON_CORRECT_LIBS).to_numpy()
    ours = np.where(ec, (obs - theo) / theo * 1e6, np.abs(obs - theo_noe) / theo_noe * 1e6)
    df["ours"] = ours
    df["ppm_true"] = (obs - theo) / theo * 1e6
    df["diff"] = np.abs(ours - df.precursor_error_ppm.to_numpy())
    bound = 0.5 * 10.0 ** (-df.precursor_mz.map(_decimals).to_numpy()) / theo * 1e6
    df["ok"] = df["diff"] <= bound * 1.01 + 1e-6
    df["junk"] = df.precursor_error_ppm.abs() > JUNK_PPM
    is_formate = (df.adduct == FORMATE).to_numpy()

    pd.set_option("display.width", 200)
    print(f"rows: {len(df)}  unparsable SMILES: {n_unparsable}")
    print(
        f"junk rows (stored |ppm| > {JUNK_PPM:g}, formate excluded): "
        f"{(df.junk & ~is_formate).mean():.2%}"
    )

    # 1) Formate: verify our offset physically, independent of the dataset's broken ppm.
    f = df[is_formate & (np.abs(df.ppm_true) < JUNK_PPM)]
    if len(f):
        implied = float(np.median(f.precursor_mz - f.M))
        print(
            f"\n{FORMATE}: median(obs - M) = {implied:.6f}  ours = "
            f"{chem.parse_adduct(FORMATE).offset:.6f}  (n={len(f)})"
        )

    # 2) Reproduction of stored ppm on clean, non-formate rows.
    clean = df[~df.junk & ~is_formate]
    rate = clean.ok.mean()
    print(f"\nreproduced within rounding (clean, non-formate rows): {rate:.4%} of {len(clean)}")
    g = clean.groupby("adduct").agg(
        n=("ok", "size"),
        ok=("ok", "mean"),
        med_diff=("diff", "median"),
        med_true_ppm=("ppm_true", "median"),
    )
    print(g.sort_values("n", ascending=False).to_string())
    g = clean.groupby("ingest_lib").agg(
        n=("ok", "size"),
        ok=("ok", "mean"),
        med_true_ppm=("ppm_true", "median"),
        p95_abs_true=("ppm_true", lambda s: s.abs().quantile(0.95)),
    )
    print(g.sort_values("n", ascending=False).to_string())
    if (~clean.ok).any():
        print("\nworst failures:")
        print(
            clean[~clean.ok]
            .nlargest(8, "diff")[["adduct", "ingest_lib", "precursor_error_ppm", "ours", "diff"]]
            .to_string()
        )

    formate_ok = len(f) == 0 or abs(implied - chem.parse_adduct(FORMATE).offset) < 1e-4
    passed = rate >= 0.995 and formate_ok
    print("\nPASS" if passed else "\nFAIL")


if __name__ == "__main__":
    main()

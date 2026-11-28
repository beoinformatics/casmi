"""Structure plausibility vs same-formula decoys (user idea 2026-11-26: the test mixes natural
products and nature-like synthetic molecules, so a candidate is plausible if it is NP-like OR easy
to make). Spectrum-free: for each validation structure, its same-formula decoys from the gate pool
(DB rows in train or COCONUT), scored by RDKit contrib NP-likeness (Ertl), SA score (lower = easier
to make; used as -SA) and the max of the two z-scores.

Metric: within-formula MRR of the truth among its decoys (0-1, higher better) and AUC (share of
decoys the truth beats; 0.5 = chance), per split. Formulas with < 2 decoys are skipped; at most
--max-decoys random decoys per query.

    python scripts/plausibility_check.py --per-split 150
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer  # noqa: E402
import sascorer  # noqa: E402

from casmi import chem  # noqa: E402

NP_MODEL = npscorer.readNPModel()


def scores(smiles: str) -> tuple[float, float]:
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return np.nan, np.nan
    try:
        return float(npscorer.scoreMol(m, NP_MODEL)), float(sascorer.calculateScore(m))
    except Exception:
        return np.nan, np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=150)
    ap.add_argument("--max-decoys", type=int, default=300)
    ap.add_argument("--out", default="artifacts/cmp/plausibility.parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    st = pd.read_parquet("artifacts/splits/structures.parquet")
    st = st[st.split.isin(["np_holdout", "nplib_holdout", "e180_holdout"])]
    st = pd.concat(
        g.sample(min(len(g), a.per_split), random_state=0) for _, g in st.groupby("split")
    )
    tr = pd.read_parquet("artifacts/train_ik14.parquet").drop_duplicates("ik14").set_index("ik14")
    st = st[st.ik14.isin(tr.index)]
    st = st.assign(formula=tr.formula.reindex(st.ik14).to_numpy(),
                   smiles=tr.normalized_smiles.reindex(st.ik14).to_numpy())  # fmt: skip
    want = sorted(set(st.formula.dropna()))
    cols = ["smiles", "formula", "in_train", "in_coconut"]
    db = pq.read_table("artifacts/db/candidates.parquet", columns=cols,
                       filters=[("formula", "in", want)]).to_pandas()  # fmt: skip
    db = db[db.in_train | db.in_coconut]
    by_f = dict(tuple(db.groupby("formula").smiles))
    rows = []
    for i, r in enumerate(st.itertuples()):
        cand = by_f.get(r.formula)
        if cand is None:
            continue
        cand = cand.to_numpy()
        cand = cand[[chem.inchikey14(s) != r.ik14 for s in cand]]
        if len(cand) < 2:
            continue
        if len(cand) > a.max_decoys:
            cand = rng.choice(cand, a.max_decoys, replace=False)
        for s, ans in [(r.smiles, True), *((c, False) for c in cand)]:
            npv, sa = scores(s)
            rows.append((r.split, r.ik14, ans, npv, sa))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(st)}", flush=True)
    d = pd.DataFrame(rows, columns=["split", "qid", "is_answer", "np", "sa"]).dropna()
    d.to_parquet(a.out, index=False)

    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    d["easy"] = -d.sa
    g = d.groupby("qid")
    d["zmax"] = np.maximum(g.np.transform(z), g.easy.transform(z))
    print("\nwithin-formula MRR / AUC of the truth among same-formula decoys (higher better; "
          "AUC 0.5 = chance)")  # fmt: skip
    for sp, gs in d.groupby("split"):
        cells = []
        for col in ("np", "easy", "zmax"):
            mrr, auc = [], []
            for _, q in gs.groupby("qid"):
                t, dec = q[q.is_answer][col].iloc[0], q[~q.is_answer][col].to_numpy()
                mrr.append(1 / (1 + (dec > t).sum()))
                auc.append(((dec < t).sum() + 0.5 * (dec == t).sum()) / len(dec))
            cells.append(f"{col} {np.mean(mrr):.3f} / {np.mean(auc):.3f}")
        print(f"  {sp:14s} n={gs.qid.nunique():3d}   " + "   ".join(cells))


if __name__ == "__main__":
    main()

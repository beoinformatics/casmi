"""Is training-data scope the ceiling? Within-formula gate MRR of the Learned Physics model by the
truth's nearest-neighbour Tanimoto to the model's training molecules (Morgan r2, 2048 bits).

    python scripts/coverage_vs_mrr.py --gate build/gate_w256_ep9.parquet --train artifacts/fragevents_full/molecules.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi: str):
    m = Chem.MolFromSmiles(smi)
    return GEN.GetFingerprint(m) if m is not None else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="build/gate_w256_ep9.parquet")
    ap.add_argument("--train", default="artifacts/fragevents_full/molecules.parquet")
    ap.add_argument("--col", default="curve")
    ap.add_argument("--extra-train", nargs="*", default=[], help="more molecule sets (what-if)")
    a = ap.parse_args()
    g = pd.read_parquet(a.gate)
    g = g[~g.skipped.astype(bool)].copy()
    g["truth"] = g.qid.str[2:]
    rr = []
    for q, d in g.groupby("qid"):
        t = d.truth.iloc[0]
        if t not in set(d.ik14) or len(d) < 2:
            continue
        s = d.set_index("ik14")[a.col]
        rank = 1 + (s > s[t]).sum() + 0.5 * ((s == s[t]).sum() - 1)
        rr.append((q, t, 1 / rank, len(d)))
    r = pd.DataFrame(rr, columns=["qid", "truth", "rr", "n_cand"])
    smi = {}
    db = pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"]).to_pandas()
    db = db[db.ik14.isin(set(r.truth))].drop_duplicates("ik14")
    smi.update(zip(db.ik14, db.smiles, strict=True))
    tr = pd.concat(
        [pd.read_parquet(p, columns=["ik14", "smiles"]) for p in [a.train, *a.extra_train]]
    )
    tr = tr[~tr.ik14.isin(set(r.truth))].drop_duplicates("ik14")  # truths are held out anyway
    tfp = [f for f in map(fp, tr.smiles) if f is not None]
    print(f"queries {len(r)}, training molecules {len(tfp)}", flush=True)
    nn = []
    for t in r.truth:
        f = fp(smi[t]) if t in smi else None
        nn.append(max(DataStructs.BulkTanimotoSimilarity(f, tfp)) if f is not None else np.nan)
    r["nn_tanimoto"] = nn
    r = r.dropna()
    bins = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.01]
    r["bin"] = pd.cut(r.nn_tanimoto, bins, right=False)
    t = r.groupby("bin", observed=True).agg(
        queries=("rr", "size"),
        mrr=("rr", "mean"),
        median_candidates=("n_cand", "median"),
        random_mrr=("n_cand", lambda n: np.mean([np.mean(1 / np.arange(1, k + 1)) for k in n])),
    )
    print("Within-formula MRR (higher better) by truth's nearest-neighbour Tanimoto to training:")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"Spearman(nn_tanimoto, rr) = {r[['nn_tanimoto', 'rr']].corr('spearman').iloc[0, 1]:.3f}")
    r.drop(columns="bin").to_parquet("build/coverage_vs_mrr.parquet", index=False)


if __name__ == "__main__":
    main()

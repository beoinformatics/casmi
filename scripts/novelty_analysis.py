"""How much does a ranker's validation MRR depend on the answer having a close relative among
the *training* structures? (2026-11-17: the question "is the model a memoriser?")

    python scripts/novelty_analysis.py --answers artifacts/parity/answers.csv \
        --evals artifacts/pod_an2/eval/fusion_pool_mono.json artifacts/eval/learned_pod_base.json

For every validation answer: max Tanimoto (Morgan r2, 2048) to any split-0 training structure,
and whether the answer is documented (PubChem literature or COCONUT; else the c2 number rests on
the train safety net in the DB). Then per evaluate.py result file: documented-only c2 MRR by
novelty bin. The answers file must be the evaluator's query list in its order (parity_test.py
build writes it with the same subsample as evaluate.py --max-queries-per-split).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as G

BINS = [0, 0.55, 0.7, 0.85, 1.01]
LABELS = ["<0.55", "0.55-0.70", "0.70-0.85", ">=0.85"]


def novelty(answers: pd.DataFrame, lib_dir: str, split_dir: str, db: str) -> pd.DataFrame:
    val = set(pd.read_parquet(Path(split_dir) / "structures.parquet").ik14)
    st = pd.read_parquet(Path(lib_dir) / "structures.parquet")
    train = st[~st.ik14.isin(val)].drop_duplicates("ik14")
    gen = G.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(s):
        m = Chem.MolFromSmiles(s)
        return gen.GetFingerprint(m) if m is not None else None

    tfp = [f for f in (fp(s) for s in train.smiles) if f is not None]
    out = answers.copy()
    out["max_tan_train"] = [
        max(DataStructs.BulkTanimotoSimilarity(f, tfp)) if (f := fp(s)) is not None else np.nan
        for s in out.smiles
    ]
    std_of = st.groupby("ik14").std_ik14.agg(set).to_dict()
    stds = sorted({s for k in out.ik14 for s in std_of.get(k, [])})
    t = pq.read_table(
        db, columns=["ik14", "n_pmid", "in_coconut"], filters=[("ik14", "in", stds)]
    ).to_pandas()
    doc = set(t.ik14[(t.n_pmid > 0) | t.in_coconut])
    out["documented"] = out.ik14.map(lambda k: any(s in doc for s in std_of.get(k, [])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="artifacts/parity/answers.csv")
    ap.add_argument("--evals", nargs="*", default=[])
    ap.add_argument("--split", default="nplib_holdout")
    ap.add_argument("--condition", default="c2")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--out", default="", help="write answers + novelty columns here (csv)")
    args = ap.parse_args()
    ans = pd.read_csv(args.answers)
    if "max_tan_train" not in ans:
        ans = novelty(ans, args.library, args.split_dir, args.db)
    if args.out:
        ans.to_csv(args.out, index=False)
    a = ans[ans.split == args.split].reset_index(drop=True)
    a["nov"] = pd.cut(a.max_tan_train, BINS, labels=LABELS, right=False)
    print(f"{args.split}: {len(a)} answers, {int(a.documented.sum())} documented")
    print("documented share by novelty bin:")
    print(a.groupby("nov", observed=False).documented.agg(["mean", "size"]).round(2).T.to_string())
    rows = []
    for f in args.evals:
        d = json.loads(Path(f).read_text())
        r = d.get("ranks", {}).get(args.split, {}).get(args.condition)
        if not r or len(r) != len(a):
            print(f"skip {f}: no {args.split}/{args.condition} ranks for {len(a)} queries")
            continue
        rr = np.array([1.0 / x if x and x > 0 else 0.0 for x in r])
        g = a.assign(rr=rr)[a.documented].groupby("nov", observed=False).rr.mean()
        row = {"predictor": Path(f).stem, **g.round(3).to_dict()}
        row["all"] = round(rr[a.documented].mean(), 3)
        rows.append(row)
    if rows:
        print(f"\nDOCUMENTED {args.split} {args.condition} MRR by novelty bin:")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

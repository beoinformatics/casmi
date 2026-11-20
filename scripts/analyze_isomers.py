"""Where does the model lose within a formula? Fingerprint twins vs real ranking errors.

For each gate query (diag-window parquet from evaluate.py ``diag_windows``), the candidates with
the answer's formula are compared with the answer by Morgan-2 / 2048-bit fingerprint (the bits
the model sees):

- fingerprint twins: candidates whose 2048 bits equal the answer's. A fingerprint model gives
  them the same score as the answer, so the expected reciprocal rank among t tied structures is
  at most mean(1 / i, i = 1..t): the representation ceiling.
- for misses: Tanimoto of the top-scored wrong candidate to the answer (near-duplicate isomer
  or a different scaffold?), and whether a richer fingerprint (Morgan-3 / 4096 bits, atom
  pairs) tells twins apart.

    python scripts/analyze_isomers.py artifacts/cmp/mergedz_emb.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from casmi.models.data import tanimoto_packed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--fp", default="artifacts/db/fp_morgan2_2048.npy")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    w = pd.read_parquet(
        args.windows, columns=["qid", "split", "ik14", "formula", "sim", "is_answer"]
    )
    af = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(af)].drop_duplicates(["qid", "ik14"])
    db = pq.read_table(args.db, columns=["ik14", "smiles"]).to_pandas()
    row_of = pd.Series(np.arange(len(db)), index=db.ik14)
    row_of = row_of[~row_of.index.duplicated()]
    w["row"] = w.ik14.map(row_of)
    w = w[w.row.notna()]
    w["row"] = w.row.astype(np.int64)
    fp = np.load(args.fp, mmap_mode="r")
    gen3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    genap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=4096)

    def rich(smi):
        m = Chem.MolFromSmiles(smi)
        return (gen3.GetFingerprint(m), genap.GetFingerprint(m)) if m else (None, None)

    recs = []
    for (sp, q), g in w.groupby(["split", "qid"]):
        if not g.is_answer.any():
            continue
        a = g[g.is_answer].iloc[0]
        others = g[~g.is_answer]
        s_ans = g[g.is_answer].sim.max()
        rank = 1 + int((others.sim > s_ans).sum())
        t = tanimoto_packed(np.asarray(fp[a.row]), np.asarray(fp[others.row.to_numpy()]))
        twins = others[t >= 1.0 - 1e-9]
        n_tw = len(twins)
        ceil = float(np.mean(1.0 / np.arange(1, n_tw + 2)))
        top_wrong_t, rich_split = np.nan, np.nan
        if len(others):
            top = others.sim.to_numpy().argmax()
            top_wrong_t = float(t[top])
        if n_tw:  # does a richer fingerprint separate the twins from the answer?
            fa = rich(db.smiles.iat[a.row])
            sep = 0
            for r in twins.row:
                fb = rich(db.smiles.iat[r])
                if fa[0] is None or fb[0] is None:
                    continue
                same3 = DataStructs.TanimotoSimilarity(fa[0], fb[0]) >= 1.0 - 1e-9
                sameap = DataStructs.TanimotoSimilarity(fa[1], fb[1]) >= 1.0 - 1e-9
                sep += not (same3 and sameap)
            rich_split = sep / n_tw
        recs.append(
            {
                "split": sp,
                "qid": q,
                "n_formula": len(g),
                "rank": rank,
                "rr": 1.0 / rank,
                "n_twins": n_tw,
                "ceiling_rr": ceil,
                "top_wrong_tanimoto": top_wrong_t,
                "twins_separated_by_richer_fp": rich_split,
                "n_near": int((t >= 0.8).sum()),
            }
        )
    r = pd.DataFrame(recs)
    for sp, g in r.groupby("split"):
        miss = g[g["rank"] > 1]
        print(f"\n== {sp}: {len(g)} queries, within-formula MRR {g.rr.mean():.3f}")
        print(
            f"  same-formula candidates: median {g.n_formula.median():.0f}, "
            f"p90 {g.n_formula.quantile(0.9):.0f}"
        )
        has = g.n_twins > 0
        med = g.n_twins[has].median() if has.any() else 0
        print(
            f"  queries with >= 1 fingerprint twin of the answer: {has.mean():.1%} "
            f"(median twins when present {med:.0f})"
        )
        print(
            f"  representation ceiling MRR (perfect model, twins tied): {g.ceiling_rr.mean():.3f}"
        )
        if (g.n_twins > 0).any():
            print(
                f"  twins a richer fingerprint (Morgan-3 4096 + atom pairs) separates: "
                f"{g.twins_separated_by_richer_fp.mean():.1%}"
            )
        print(f"  answer ranked 1st: {(g['rank'] == 1).mean():.1%}; misses {len(miss)}")
        if len(miss):
            tw = miss.top_wrong_tanimoto
            print(
                "  misses, Tanimoto(top wrong, answer): "
                f"= 1 (twin) {(tw >= 1 - 1e-9).mean():.1%}, "
                f"0.8-1 {((tw >= 0.8) & (tw < 1 - 1e-9)).mean():.1%}, "
                f"0.5-0.8 {((tw >= 0.5) & (tw < 0.8)).mean():.1%}, < 0.5 {(tw < 0.5).mean():.1%}"
            )
            bins = pd.cut(
                miss["rank"], [1, 2, 3, 5, 10, 1e9], labels=["2", "3", "4-5", "6-10", ">10"]
            )
            print("  miss ranks:", bins.value_counts(sort=False).to_dict())
    if args.out:
        r.to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()

"""How much does formula-level peak explanation discriminate within a ±ppm DB window?

    python scripts/formula_check.py --splits np_tune nplib_holdout --n 300

For each validation query (sim-class-2 view: library spectra of the structure removed, structure
in the DB): take the ±ppm candidate window, group by formula, score every distinct formula with
several scoring variants, and report where the true formula lands under each.

Variants: raw explained-intensity share at 15 / 10 ppm, and decoy-normalised versions (share
minus the share explained for the same spectrum shifted by +0.4 Da, which removes the advantage
large formulas have at explaining arbitrary peaks).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import chem, splits  # noqa: E402
from casmi.candidates.baseline import query_mass  # noqa: E402
from casmi.candidates.db import CandidateDB  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.formula import FormulaConfig, FormulaScorer  # noqa: E402

DECOY_SHIFT = 0.4  # Da


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["np_tune"])
    ap.add_argument("--n", type=int, default=0, help="queries per split (0 = all)")
    ap.add_argument("--ppm", type=float, default=10.0, help="candidate window")
    ap.add_argument("--max-spectra", type=int, default=8, help="spectra per query used")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--out", default="artifacts/eval/formula_check.json")
    args = ap.parse_args()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    lib = SpectralLibrary(args.library)
    db = CandidateDB(args.db)
    scorers = {
        "15": FormulaScorer(FormulaConfig(ppm=15.0, min_da=0.003)),
        "10": FormulaScorer(FormulaConfig(ppm=10.0, min_da=0.002)),
    }
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    recs = []
    for split in args.splits:
        qs = [q for q in queries if q.split == split]
        if args.n and len(qs) > args.n:
            qs = [qs[i] for i in sorted(rng.choice(len(qs), args.n, replace=False))]
        t1 = time.time()
        for q in qs:
            true_f = chem.formula(q.smiles)
            m = query_mass(q.precursor_mz, q.adducts)
            win = db.query(m, ppm=args.ppm)
            formulas = win.formula.dropna().unique().tolist()
            base = {
                "split": split,
                "qid": q.qid,
                "n_formulas": len(formulas),
                "n_candidates": int(len(win)),
                "in_window": true_f in formulas,
            }
            if not base["in_window"]:
                recs.append(base)
                continue
            k = args.max_spectra
            spectra = [lib.spectrum(r) for r in q.rows[:k]]
            decoys = [(mz + DECOY_SHIFT, it) for mz, it in spectra]
            prec, add = q.precursor_mz[:k], q.adducts[:k]
            base["n_cand_true_formula"] = int((win.formula == true_f).sum())
            for tag, fs in scorers.items():
                raw = fs.score_formulas(formulas, spectra, prec, add)
                dec = fs.score_formulas(formulas, decoys, prec, add)
                norm = {f: raw[f] - dec[f] for f in raw}
                for name, sc in ((f"raw{tag}", raw), (f"norm{tag}", norm)):
                    s_true = sc[true_f]
                    others = np.array([v for f, v in sc.items() if f != true_f])
                    better = int(np.sum(others > s_true + 1e-9))
                    base[f"{name}_score_true"] = s_true
                    base[f"{name}_rank"] = better + 1  # ties broken in our favour
            recs.append(base)
        dt = (time.time() - t1) / max(1, len(qs))
        print(f"{split}: {len(qs)} queries, {dt:.2f} s/query", flush=True)

    df = pd.DataFrame(recs)
    out = []
    for split, d in df.groupby("split"):
        dd = d[d.in_window]
        rec = {
            "split": split,
            "n": len(d),
            "true_in_window": float(d.in_window.mean()),
            "formulas_per_window_median": float(dd.n_formulas.median()),
            "candidates_per_window_median": float(dd.n_candidates.median()),
            "share_of_window_with_true_formula": float(
                (dd.n_cand_true_formula / dd.n_candidates).median()
            ),
            "random_mrr": float((1 / dd.n_formulas).mean()),
        }
        for name in ("raw15", "raw10", "norm15", "norm10"):
            rec[f"{name}_top1"] = float((dd[f"{name}_rank"] == 1).mean())
            rec[f"{name}_mrr"] = float((1 / dd[f"{name}_rank"]).mean())
        out.append(rec)
    table = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(table.T.to_string(float_format=lambda x: f"{x:.3f}"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"args": vars(args), "summary": out, "records": recs}, indent=1, default=float)
    )
    print(f"-> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

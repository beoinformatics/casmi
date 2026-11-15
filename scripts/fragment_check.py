"""Does in-silico fragmentation separate the true structure from its isomers?

    python scripts/fragment_check.py --splits np_tune nplib_holdout --n 300 --decoys 30

Sim-class-2 view: for each query, the DB candidates in the ±ppm window that share the true
structure's formula (isomers; the formula-level score cannot separate these). Up to ``--decoys``
of them are sampled, every one is scored with casmi.fragment.FragmentScorer on up to
``--max-spectra`` query spectra, and the rank of the true structure among them is reported for
each score variant (ties counted half against us), against the random baseline.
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
from casmi.fragment import FragmentConfig, FragmentScorer  # noqa: E402

SCORES = ("share", "share_w", "n_frac")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["np_tune"])
    ap.add_argument("--n", type=int, default=0, help="queries per split (0 = all)")
    ap.add_argument("--decoys", type=int, default=30, help="isomer decoys sampled per query")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--out", default="artifacts/eval/fragment_check.json")
    args = ap.parse_args()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    lib = SpectralLibrary(args.library)
    db = CandidateDB(args.db, meta=None)
    fs = FragmentScorer(FragmentConfig(max_depth=args.max_depth))
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    recs = []
    for split in args.splits:
        qs = [q for q in queries if q.split == split]
        if args.n and len(qs) > args.n:
            qs = [qs[i] for i in sorted(rng.choice(len(qs), args.n, replace=False))]
        t1, n_cand = time.time(), 0
        for q in qs:
            key = chem.inchikey14(q.smiles)
            true_f = chem.formula(q.smiles)
            win = db.query(query_mass(q.precursor_mz, q.adducts), ppm=args.ppm)
            iso = win[win.formula == true_f]
            is_true = np.array([chem.inchikey14(s) == key for s in iso.smiles])
            if not is_true.any():
                recs.append({"split": split, "qid": q.qid, "in_window": False})
                continue
            true_smi = iso.smiles[is_true].iloc[0]
            dec = iso.smiles[~is_true].tolist()
            if len(dec) > args.decoys:
                dec = [dec[i] for i in rng.choice(len(dec), args.decoys, replace=False)]
            k = args.max_spectra
            spectra = [lib.spectrum(r) for r in q.rows[:k]]
            prec, add = q.precursor_mz[:k], q.adducts[:k]
            s_true = fs.score(true_smi, spectra, prec, add)
            s_dec = [fs.score(s, spectra, prec, add) for s in dec]
            n_cand += 1 + len(dec)
            rec = {
                "split": split,
                "qid": q.qid,
                "in_window": True,
                "n_isomers": int(len(iso)),
                "n_decoys": len(dec),
                "heavy": int(fs._frag(true_smi).n_heavy) if fs._frag(true_smi) else -1,
            }
            for name in SCORES:
                st = s_true[name]
                others = np.array([d[name] for d in s_dec], dtype=float)
                others = others[~np.isnan(others)]
                if np.isnan(st):
                    rec[f"{name}_rank"] = np.nan
                    continue
                higher = int((others > st + 1e-9).sum())
                tied = int((np.abs(others - st) <= 1e-9).sum())
                rec[f"{name}_true"] = st
                rec[f"{name}_dec_mean"] = float(others.mean()) if len(others) else np.nan
                rec[f"{name}_rank"] = 1 + higher + tied / 2
            recs.append(rec)
        dt = time.time() - t1
        print(
            f"{split}: {len(qs)} queries, {dt / max(1, len(qs)):.1f} s/query,"
            f" {1000 * dt / max(1, n_cand):.0f} ms/candidate",
            flush=True,
        )

    df = pd.DataFrame(recs)
    out = []
    for split, d in df.groupby("split"):
        dd = d[d.in_window & (d.n_decoys > 0)]
        n_alt = dd.n_decoys + 1
        rec = {
            "split": split,
            "n": int(len(d)),
            "true_in_window": float(d.in_window.mean()),
            "with_decoys": int(len(dd)),
            "isomers_median": float(dd.n_isomers.median()),
            "random_mrr": float((1 / n_alt).mean()),
            "random_top1": float((1 / n_alt).mean()),
        }
        for name in SCORES:
            r = dd[f"{name}_rank"]
            rec[f"{name}_mrr"] = float((1 / r).mean())
            rec[f"{name}_top1"] = float((r <= 1).mean())
            rec[f"{name}_true_mean"] = float(dd[f"{name}_true"].mean())
            rec[f"{name}_dec_mean"] = float(dd[f"{name}_dec_mean"].mean())
        out.append(rec)
    table = pd.DataFrame(out).set_index("split").T
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"args": vars(args), "summary": out, "records": recs}, indent=1, default=float)
    )
    print(f"-> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

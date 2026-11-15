"""How well does documentation depth separate the true structure from its ±10 ppm window?

    python scripts/check_doc_prior.py --splits np_tune nplib_holdout --n 400

Sim-class-2 view (structure in the DB, no spectra used): for every query take the ±ppm window,
find the true structure's rows (metric IK14 of the candidate SMILES), and report
  - feature rates for the true structure vs all window candidates (dep_spectral, dep_np, ...),
  - MRR@25 of the true structure when the window is ranked by prior alone, for several priors.
A prior that ranks well here is a good fusion feature; one that does not is noise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import chem, splits  # noqa: E402
from casmi.candidates.baseline import query_mass  # noqa: E402
from casmi.candidates.db import CandidateDB  # noqa: E402
from casmi.candidates.learned import LearnedConfig, doc_prior  # noqa: E402

FEATURES = ["in_coconut", "dep_spectral", "dep_np", "dep_mona", "dep_massbank", "dep_nist_ms"]
COUNTS = ["n_pmid", "n_sid", "n_syn", "n_cids"]
PRIORS = {
    "003 (coconut + pmid/5)": LearnedConfig(),
    "+spectral 1": LearnedConfig(w_spectral=1.0),
    "+spectral 2": LearnedConfig(w_spectral=2.0),
    "+np 0.5": LearnedConfig(w_np=0.5),
    "+sid 0.2": LearnedConfig(w_sid=0.2),
    "+syn 0.2": LearnedConfig(w_syn=0.2),
    "all (spec 1, np .5, sid .2, syn .2)": LearnedConfig(
        w_spectral=1, w_np=0.5, w_sid=0.2, w_syn=0.2
    ),
    "spectral only": LearnedConfig(w_coconut=0, w_pmid=0, w_spectral=1.0),
    "sid only": LearnedConfig(w_coconut=0, w_pmid=0, w_sid=1.0),
}


@cache
def ik14(smiles: str) -> str | None:
    return chem.inchikey14(smiles)


def mrr25(rank: np.ndarray) -> float:
    return float(np.where(rank <= 25, 1.0 / rank, 0.0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["np_tune", "nplib_holdout"])
    ap.add_argument("--n", type=int, default=0, help="queries per split (0 = all)")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--out", default="artifacts/eval/doc_prior_check.json")
    args = ap.parse_args()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    db = CandidateDB(args.db)
    if not db.meta:
        raise SystemExit("no cid_meta.parquet next to the DB; run scripts/build_cid_meta.py")
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    summary = []
    for split in args.splits:
        qs = [q for q in queries if q.split == split]
        if args.n and len(qs) > args.n:
            qs = [qs[i] for i in sorted(rng.choice(len(qs), args.n, replace=False))]
        t1 = time.time()
        true_rows, cand_rows, ranks = [], [], {k: [] for k in PRIORS}
        n_in = 0
        for q in qs:
            key = ik14(q.smiles)
            win = db.query(query_mass(q.precursor_mz, q.adducts), ppm=args.ppm)
            if not len(win):
                continue
            is_true = np.array([ik14(s) == key for s in win.smiles])
            if not is_true.any():
                continue
            n_in += 1
            true_rows.append(win[is_true].iloc[[0]])
            cand_rows.append(win[~is_true])
            for name, cfg in PRIORS.items():
                p = doc_prior(win, cfg)
                best_true = p[is_true].max()
                # rank = 1 + number of distinct wrong structures scoring strictly higher
                # (ties broken in our favour, matching evaluate's stable sort is optimistic;
                # use the pessimistic half-tie instead)
                higher = int((p[~is_true] > best_true).sum())
                tied = int((p[~is_true] == best_true).sum())
                ranks[name].append(1 + higher + tied / 2)
        tr, ca = pd.concat(true_rows), pd.concat(cand_rows)
        rec = {
            "split": split,
            "n": len(qs),
            "true_in_window": n_in / max(1, len(qs)),
            "window_median": float(ca.groupby(level=0).size().median()) if len(ca) else 0,
        }
        for f in FEATURES:
            if f in tr:
                rec[f"{f}_true"] = float(tr[f].astype(float).mean())
                rec[f"{f}_cand"] = float(ca[f].astype(float).mean())
        for c in COUNTS:
            if c in tr:
                rec[f"{c}_true_med"] = float(tr[c].median())
                rec[f"{c}_cand_med"] = float(ca[c].median())
                rec[f"{c}_true_gt0"] = float((tr[c] > 0).mean())
                rec[f"{c}_cand_gt0"] = float((ca[c] > 0).mean())
        for name in PRIORS:
            r = np.array(ranks[name])
            rec[f"mrr | {name}"] = mrr25(r)
            rec[f"top1 | {name}"] = float((r <= 1).mean())
        summary.append(rec)
        print(
            f"{split}: {len(qs)} queries, {(time.time() - t1) / max(1, len(qs)):.2f} s/query",
            flush=True,
        )

    table = pd.DataFrame(summary).set_index("split").T
    pd.set_option("display.width", 200)
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"args": vars(args), "summary": summary}, indent=1, default=float)
    )
    print(f"-> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

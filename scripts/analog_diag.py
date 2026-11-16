"""Analog-propagation ceiling diagnostic (meta/analog_plan.md, Step 0).

    python scripts/analog_diag.py --splits np_holdout nplib_holdout --conditions c2 c2e \
        --max-queries-per-split 300 --out artifacts/analog_diag

For every evaluation query (same selection as scripts/evaluate.py) and condition, with the
library / analog masks set exactly as the evaluator sets them:
  * the analogs the index finds (count, best similarity, mass shift to the best one),
  * how similar the TRUE structure is to them (Tanimoto to the best analog, max over analogs,
    vote-weighted mean) -- the ceiling: can analog evidence point at the answer at all,
  * the rank of the truth in the +-10 ppm DB window by: contrastive model alone, model + 0.1 prior
    (the 003 rule), analog vote alone, and model + w * vote for a few w.
Per-query rows go to <out>/queries.parquet; the summary (MRR@25 / recall@25 by split, condition
and documented-answer flag) is printed and saved as <out>/summary.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Learned, build_context, build_queries  # noqa: E402
from rdkit import DataStructs  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.candidates.analog import AnalogConfig, AnalogIndex, _fps, vote  # noqa: E402
from casmi.candidates.baseline import query_mass  # noqa: E402
from casmi.candidates.combined import prior  # noqa: E402
from casmi.models import featurize as F  # noqa: E402

COMBO_W = (0.5, 1.0, 2.0)


def rank_of(score: np.ndarray, truth: np.ndarray) -> int:
    """1-based rank of the best-scoring truth row (0 = no truth row)."""
    if not truth.any():
        return 0
    order = np.argsort(-score, kind="stable")
    pos = np.flatnonzero(truth[order])
    return int(pos[0]) + 1


def mrr(ranks, k: int = 25) -> float:
    r = np.asarray(ranks, float)
    return float(np.mean(np.where((r > 0) & (r <= k), 1 / np.maximum(r, 1), 0.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--splits", nargs="+", default=["np_holdout", "nplib_holdout"])
    ap.add_argument("--conditions", nargs="+", default=["c2", "c2e"])
    ap.add_argument("--max-queries-per-split", type=int, default=300)
    ap.add_argument("--model", default="artifacts/models/gpu3")
    ap.add_argument("--analog", default="artifacts/analog")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--exact", type=int, default=0, help="modified-cosine re-scored rows (0 = off)")
    ap.add_argument("--w-inst", type=float, default=0.0, help="AnalogConfig.w_inst")
    ap.add_argument("--ce-tau", type=float, default=0.0, help="AnalogConfig.ce_tau")
    ap.add_argument("--out", default="artifacts/analog_diag")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    keep = []
    for split in args.splits:
        qs = [q for q in queries if q.split == split]
        step = max(1, len(qs) // args.max_queries_per_split)
        keep += qs[::step][: args.max_queries_per_split]
    queries = keep
    print(f"{len(queries)} queries", flush=True)

    pred = Learned(model=args.model, db=args.db, prior_weight=0.1)
    base, learned = pred.ranker, pred.learned
    aidx = AnalogIndex(
        args.analog, AnalogConfig(exact_top_rows=args.exact, w_inst=args.w_inst, ce_tau=args.ce_tau)
    )
    if aidx.n_lib_rows != len(pred.lib.meta) and aidx.n_lib_rows > len(pred.lib.meta):
        raise SystemExit("analog index covers more library rows than the loaded library")
    an_mass = dict(zip(aidx.ik14, aidx.mass, strict=True))  # structure mass per analog ik14
    # documented answer: PubChem literature or COCONUT (train-only DB entries are a validation
    # artefact; hidden-test class-2 answers are documented by definition)
    import pyarrow.parquet as pq

    truth_std = {q.qid: set(base.std_of.get(q.ik14, [])) for q in queries}
    allstd = sorted({s for v in truth_std.values() for s in v})
    t = pq.read_table(
        args.db, columns=["ik14", "n_pmid", "in_coconut"], filters=[("ik14", "in", allstd)]
    ).to_pandas()
    doc_std = set(t.ik14[(t.n_pmid > 0) | t.in_coconut])
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    recs = []
    for cond in args.conditions:
        ctx = build_context(cond, rows, assign)
        pred.prepare(ctx)
        aidx.set_mask(ctx.library)
        t1 = time.time()
        for i, q in enumerate(queries):
            spectra = [pred.lib.spectrum(r) for r in q.rows]
            modes = pred.lib.mode[q.rows]
            m = query_mass(q.precursor_mz, q.adducts)
            win = base.db.query(m, ppm=args.ppm)
            if base.exclude_std:
                win = win[~win.ik14.isin(base.exclude_std)]
            rec = {
                "qid": q.qid,
                "split": q.split,
                "condition": cond,
                "documented": bool(truth_std[q.qid] & doc_std),
                "mass": m,
                "n_window": len(win),
                "truth_in_window": bool(win.ik14.isin(truth_std[q.qid]).any()),
            }
            # ---- analogs and the ceiling
            an = aidx.analogs(
                spectra,
                q.precursor_mz,
                modes,
                m,
                lib=pred.lib if args.exact else None,
                ces=pred.ce[q.rows],
                instruments=pred.inst[q.rows],
            )
            asmi = [base.smiles_of.get(k) for k in an.index]
            ok = [j for j, s in enumerate(asmi) if s]
            an, asmi = an.iloc[ok], [asmi[j] for j in ok]
            rec["an_n"] = len(an)
            rec["an_max_sim"] = float(an.iloc[0]) if len(an) else 0.0
            rec["an_shift"] = abs(m - an_mass.get(an.index[0], m)) if len(an) else np.nan
            tfp = _fps([q.smiles])[0]
            afp = _fps(asmi) if len(an) else []
            if tfp is not None and afp:
                tans = np.array(
                    [DataStructs.TanimotoSimilarity(tfp, f) if f is not None else 0.0 for f in afp]
                )
                w = an.to_numpy() ** 4
                rec["truth_tan_best"] = float(tans[0])
                rec["truth_tan_max"] = float(tans.max())
                rec["truth_tan_vote"] = float((w * tans).sum() / w.sum())
                rec["truth_is_analog"] = bool(any(k in truth_std[q.qid] for k in an.index))
            else:
                rec["truth_tan_best"] = rec["truth_tan_max"] = rec["truth_tan_vote"] = 0.0
                rec["truth_is_analog"] = False
            # ---- ranks of the truth in the window
            if len(win):
                truth = win.ik14.isin(truth_std[q.qid]).to_numpy()
                with torch.no_grad():
                    ce, inst = pred.ce[q.rows], pred.inst[q.rows]
                    s = learned.embed_spectra(spectra, q.precursor_mz, q.adducts, modes, ce, inst)
                    bits = torch.from_numpy(F.unpack(np.asarray(learned.fp[win.index.to_numpy()])))
                    mol = learned.model.mol(bits.to(learned.device))
                    sim = (s @ mol.T).cpu().numpy().mean(0)
                pr = prior(win, 0.0)
                v = vote(win.smiles.tolist(), an, asmi, 4.0) if len(an) else np.zeros(len(win))
                rec["rank_model"] = rank_of(sim, truth)
                rec["rank_model_prior"] = rank_of(sim + 0.1 * pr, truth)
                rec["rank_vote"] = rank_of(v, truth) if len(an) else 0
                rec["rank_prior"] = rank_of(pr, truth)
                for w in COMBO_W:
                    rec[f"rank_combo{w:g}"] = rank_of(sim + 0.1 * pr + w * v, truth)
                rec["vote_max"] = float(v.max()) if len(v) else 0.0
            if (i + 1) % 50 == 0:
                print(f"  [{cond}] {i + 1}/{len(queries)} {time.time() - t1:.0f}s", flush=True)
            recs.append(rec)
        print(f"[{cond} done] {(time.time() - t1) / len(queries) * 1e3:.0f} ms/query", flush=True)

    df = pd.DataFrame(recs)
    df.to_parquet(out / "queries.parquet", index=False)
    rank_cols = [c for c in df.columns if c.startswith("rank_")]
    lines = []
    for (split, cond, doc), g in df.groupby(["split", "condition", "documented"]):
        row = {
            "split": split,
            "condition": cond,
            "documented": doc,
            "n": len(g),
            "truth_in_window": g.truth_in_window.mean(),
            "has_analog": (g.an_n > 0).mean(),
            "truth_is_analog": g.truth_is_analog.mean(),
            "tan_max>=0.5": (g.truth_tan_max >= 0.5).mean(),
            "tan_max>=0.7": (g.truth_tan_max >= 0.7).mean(),
            "tan_best_median": g.truth_tan_best.median(),
        }
        for c in rank_cols:
            row[f"mrr_{c[5:]}"] = mrr(g[c].fillna(0))
            row[f"r25_{c[5:]}"] = float(((g[c] > 0) & (g[c] <= 25)).mean())
        lines.append(row)
    summary = pd.DataFrame(lines)
    summary.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(summary.round(3).to_string(index=False))
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    print(f"done in analog_diag ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

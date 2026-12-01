"""Analog vote for every candidate of saved diag windows (second-engine study, plan_competitive.md
workstream 2). Adds a ``vote`` column (sim**4-weighted mean Tanimoto to the query's analogs,
exact modified cosine on the 300 best proxy rows) plus per-query ``an_max_sim`` to a copy of the
windows parquet; scoring variants is left to ``scripts/second_engine_eval.py``.

Library / analog masking follow scripts/evaluate.py for c2: the query structure's train spectra
are out of the library, and no validation structure's external spectra may vote.

    python scripts/analog_window_vote.py artifacts/cmp/peakatom_Dcut.parquet \
        --out build/vote_Dcut_gate.parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Baseline, build_context, build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.candidates.analog import AnalogConfig, AnalogIndex, vote_features  # noqa: E402
from casmi.candidates.baseline import query_mass  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--analog", default="artifacts/analog_ext")
    ext = ["artifacts/library_ext_massbank", "artifacts/library_ext_gnps"]
    ap.add_argument("--library-extra", nargs="*", default=ext)
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--exact", type=int, default=300)
    ap.add_argument("--power", type=float, default=4.0)
    ap.add_argument("--shuffle", action="store_true",
                    help="control: each query votes with the analogs of the next query of similar"
                    " mass (structure-likeness to the library without this spectrum's evidence)")
    ap.add_argument("--cross", action="store_true", help="cross-polarity analogs (28 Nov)")
    ap.add_argument("--cross-weight", type=float, default=1.0)
    ap.add_argument("--neg-only", action="store_true", help="queries with a negative spectrum")
    ap.add_argument("--dump-analogs", default="",
                    help="also write each query's analogs (qid, ik14, sim, smiles) to this parquet")
    a = ap.parse_args()
    t0 = time.time()
    w = pd.read_parquet(a.windows)
    cond = w.cond.iloc[0]
    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    sd = Path("artifacts/splits")
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    want = set(w.qid)
    queries = [q for q in build_queries(rows, assign, struct) if q.qid in want]
    print(f"{len(queries)} of {len(want)} window queries rebuilt ({cond})", flush=True)

    pred = Baseline(db=a.db, library_extra=a.library_extra)
    lib, base = pred.lib, pred.ranker
    aidx = AnalogIndex(a.analog, AnalogConfig(exact_top_rows=a.exact, cross_polarity=a.cross,
                                              cross_weight=a.cross_weight))  # fmt: skip
    if aidx.n_lib_rows != len(lib.meta):
        raise SystemExit(f"analog index {aidx.n_lib_rows:,} rows vs library {len(lib.meta):,}")
    ctx = build_context(cond, rows, assign)
    pred.prepare(ctx)
    aidx.set_mask(ctx.library, ctx.extra["val_ik14"])
    smi = pq.read_table(a.db, columns=["ik14", "smiles"],
                        filters=[("ik14", "in", sorted(set(w.ik14)))]).to_pandas()  # fmt: skip
    smi = dict(zip(smi.ik14, smi.smiles, strict=True))
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    if a.shuffle:  # analogs from the mass-neighbour query (same mass range, other spectra)
        queries = sorted(queries, key=lambda q: query_mass(q.precursor_mz, q.adducts))
        donor = {q.qid: queries[(i + 1) % len(queries)] for i, q in enumerate(queries)}
    if a.neg_only:
        queries = [q for q in queries if (lib.mode[q.rows] == "negative").any()]
        print(f"{len(queries)} queries with a negative spectrum", flush=True)
    parts, dumps, t1 = [], [], time.time()
    for i, q in enumerate(queries):
        g = w[w.qid == q.qid].copy()
        spectra = [lib.spectrum(r) for r in q.rows]
        m = query_mass(q.precursor_mz, q.adducts)
        d = donor[q.qid] if a.shuffle else q
        if a.shuffle:
            spectra, m = [lib.spectrum(r) for r in d.rows], query_mass(d.precursor_mz, d.adducts)
        an = aidx.analogs(spectra, d.precursor_mz, lib.mode[d.rows], m, lib=lib)
        asmi = [base.smiles_of.get(k) for k in an.index]
        ok = [j for j, s in enumerate(asmi) if s]
        an, asmi = an.iloc[ok], [asmi[j] for j in ok]
        v = vote_features([smi.get(k) for k in g.ik14], an, asmi, a.power)
        g["vote"], g["an_top1"], g["an_tmax"] = v  # zeros when there are no analogs
        g["an_max_sim"] = float(an.iloc[0]) if len(an) else 0.0
        g["an_n"] = len(an)
        parts.append(g)
        if a.dump_analogs:
            dumps.append(pd.DataFrame({"qid": q.qid, "ik14": an.index, "sim": an.to_numpy(),
                                       "smiles": asmi}))  # fmt: skip
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(queries)} {time.time() - t1:.0f}s", flush=True)
            pd.concat(parts).to_parquet(a.out + ".partial.parquet", index=False)
    pd.concat(parts).to_parquet(a.out, index=False)
    if a.dump_analogs:
        pd.concat(dumps, ignore_index=True).to_parquet(a.dump_analogs, index=False)
    print(f"-> {a.out} ({(time.time() - t1) / len(queries):.2f} s/query)", flush=True)


if __name__ == "__main__":
    main()

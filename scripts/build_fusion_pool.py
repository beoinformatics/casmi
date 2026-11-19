"""Fusion training rows from a pool of *train* structures that look like hidden-test class 2.

    python scripts/build_fusion_pool.py --n 1000 --conditions c2 c1 \
        --analog artifacts/analog_ext --library-extra artifacts/library_ext_massbank \
        artifacts/library_ext_gnps --analog-exact 300 --generate --out artifacts/fusion/pool.parquet

Why: every fusion trained on np_tune + e180 failed on documented nplib answers (EXPERIMENTS,
2026-11-16): np_tune windows are decided by the documentation prior, e180 answers are drug-like
and undocumented. The hidden test's class-2 compounds are documented, NP-like, with no public
spectra. This script builds exactly such windows from train structures that are in no validation
split: documented (PubChem literature or COCONUT), NP-score >= the splits' threshold, spectra from
the non-timsTOF NP libraries (NPLIB_LIBS), test adducts, mass in range. Under c2 every pool
structure's spectra leave the reference library and its depositor flags are masked (006 leak
rule); under c1 its non-query spectra stay (library hit).

Caveat: the contrastive model (gpu3) saw these structures in training, so its similarity features
are optimistic for the answer. The judge (documented nplib_holdout) never saw them, so a fusion
that over-trusts the model will show it there.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
from evaluate import Context, Learned, Query  # noqa: E402

from casmi import chem, splits  # noqa: E402
from casmi.fusion import FusionConfig, FusionFeaturizer  # noqa: E402

torch.set_num_threads(min(8, os.cpu_count() or 1))
PROGRESS_EVERY = 100


def pick_pool(rows, assign, db_path: str, std_of: dict, n: int, thr: float, seed: int, max_q: int):
    """Documented, NP-like train structures with NPLIB_LIBS spectra; returns (ik14 list, query
    rows per ik14)."""
    rng = np.random.default_rng(seed)
    split = assign.split.to_numpy()
    junk = assign.junk.to_numpy()
    test_adduct = rows.adduct.isin(chem.TEST_ADDUCTS).to_numpy()
    in_range = ((rows.mass >= 140.0) & (rows.mass <= 1200.0)).to_numpy()
    ok_rows = (split == 0) & ~junk & test_adduct & in_range
    ok_rows &= rows.ingest_lib.isin(splits.NPLIB_LIBS).to_numpy()
    timstof_ik = set(rows.ik14[rows.ingest_lib.isin(["enveda-180", "enveda-np-examples"])])
    cand = np.array(sorted(set(rows.ik14[ok_rows]) - timstof_ik))
    rng.shuffle(cand)
    score = splits._np_scorer()
    smi_of = rows.drop_duplicates("ik14").set_index("ik14").normalized_smiles
    # documented = an external source with literature or COCONUT (DB standard IK14s)
    picked, batch = [], 4000
    for start in range(0, len(cand), batch):
        chunk = cand[start : start + batch]
        stds = sorted({s for k in chunk for s in std_of.get(k, [])})
        t = pq.read_table(
            db_path, columns=["ik14", "n_pmid", "in_coconut"], filters=[("ik14", "in", stds)]
        ).to_pandas()
        doc = set(t.ik14[(t.n_pmid > 0) | t.in_coconut])
        for k in chunk:
            if not any(s in doc for s in std_of.get(k, [])):
                continue
            try:
                if score(smi_of[k]) < thr:
                    continue
            except Exception:
                continue
            picked.append(k)
            if len(picked) >= n:
                break
        if len(picked) >= n:
            break
    pool = set(picked)
    qrows = {}
    idx_all = np.flatnonzero(ok_rows & rows.ik14.isin(pool).to_numpy())
    for k, idx in pd.Series(idx_all).groupby(rows.ik14.to_numpy()[idx_all]):
        idx = idx.to_numpy()
        qrows[k] = np.sort(rng.choice(idx, size=min(max_q, len(idx)), replace=False))
    return picked, qrows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="pool structures")
    ap.add_argument("--conditions", nargs="*", default=["c2", "c1"])
    ap.add_argument("--model", default="artifacts/models/gpu3")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--frag-top-k", type=int, default=20)
    ap.add_argument("--fwd-model", default="", help="cleavage model dir (fwd_cos feature)")
    ap.add_argument("--proton-model", default="", help="casmi.models.proton dir (frag_charge)")
    ap.add_argument("--cleave-model", default="", help="with --proton-model: ffm_* features")
    ap.add_argument("--db-keep", nargs="*", default=[], help="CandidateDB.restrict flags")
    ap.add_argument("--fwd-max-heavy", type=int, default=45)
    ap.add_argument("--analog", default="")
    ap.add_argument("--analog-exact", type=int, default=0)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--library-extra", nargs="*", default=[])
    ap.add_argument("--max-query-spectra", type=int, default=9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--out", default="artifacts/fusion/pool.parquet")
    ap.add_argument(
        "--resume", action="store_true", help="keep existing parts and skip their (condition, qid)"
    )
    ap.add_argument("--shard", default="", help="i/n: process queries i::n (parallel shards)")
    args = ap.parse_args()
    t0 = time.time()

    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    thr = float(pd.read_json(sd / "info.json", typ="series")["np_score_threshold"])
    fwd_kw = (
        {
            "fwd_model": args.fwd_model,
            "fwd_weight": 0.15,
            "frag_weight": 0.1,
            "rerank_max_heavy": args.fwd_max_heavy,
            "rerank_adducts": ["[M+H]+", "[M-H]-"],
        }
        if args.fwd_model
        else {}
    )
    if args.proton_model:
        fwd_kw["proton_model"] = args.proton_model
    if args.cleave_model:
        fwd_kw["cleave_model"] = args.cleave_model
    pred = Learned(
        model=args.model,
        db=args.db,
        library_extra=tuple(args.library_extra),
        **fwd_kw,
        db_keep=tuple(args.db_keep),
    )
    std_of = pred.ranker.std_of
    picked, qrows = pick_pool(
        rows, assign, args.db, std_of, args.n, thr, args.seed, args.max_query_spectra
    )
    pool = set(picked)
    print(f"pool: {len(picked)} structures, np threshold {thr:.3f}", flush=True)
    smi_of = rows.drop_duplicates("ik14").set_index("ik14").normalized_smiles
    queries = [
        Query(
            qid=f"p_{k}",
            split="pool",
            ik14=k,
            smiles=smi_of[k],
            rows=qrows[k],
            precursor_mz=rows.precursor_mz.to_numpy()[qrows[k]],
            adducts=rows.adduct.to_numpy()[qrows[k]].tolist(),
        )
        for k in picked
        if k in qrows
    ]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        queries = queries[si::sn]
        print(f"shard {si}/{sn}: {len(queries)} queries", flush=True)
        args.out = str(Path(args.out).with_suffix(f".s{si}of{sn}.parquet"))
    aidx = None
    if args.analog:
        from casmi.candidates.analog import AnalogIndex

        aidx = AnalogIndex(args.analog)
        if aidx.n_lib_rows != len(pred.lib.meta):
            raise SystemExit("analog index / library layout mismatch (same --library-extra?)")
    fcfg = FusionConfig(
        frag_top_k=args.frag_top_k, analog_exact_rows=args.analog_exact, generate=args.generate
    )
    fz = FusionFeaturizer(pred.learned, fcfg, fragment=pred.learned.frag, analog=aidx, ffm=pred.ffm)
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    split = assign.split.to_numpy()
    junk = assign.junk.to_numpy()
    in_pool = rows.ik14.isin(pool).to_numpy()
    is_q = np.zeros(len(rows), bool)
    for q in queries:
        is_q[q.rows] = True
    out = Path(args.out)
    parts_dir = out.with_suffix(".parts")
    done: set[tuple[str, str]] = set()
    if args.resume and parts_dir.exists() and any(parts_dir.glob("part-*.parquet")):
        prev = pd.read_parquet(parts_dir, columns=["condition", "qid"]).drop_duplicates()
        done = set(zip(prev.condition, prev.qid, strict=True))
        print(
            f"resume: {len(done)} (condition, query) pairs already done in {parts_dir}", flush=True
        )
    elif parts_dir.exists():
        for f in parts_dir.glob("part-*.parquet"):
            f.unlink()
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts, n_part = [], len(list(parts_dir.glob("part-*.parquet")))

    def flush():
        nonlocal parts, n_part
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(
                parts_dir / f"part-{n_part:04d}.parquet", index=False
            )
            n_part += 1
            parts = []

    cand = rows.drop_duplicates("ik14")[["ik14", "normalized_smiles", "mass"]]
    cand = cand.rename(columns={"normalized_smiles": "smiles"})
    cand = cand.sort_values("mass", kind="stable").reset_index(drop=True)
    for cond in args.conditions:
        # library: train rows minus junk minus the pool's spectra (c2) / minus its query rows (c1)
        lib = (split == 0) & ~junk & (~in_pool if cond == "c2" else ~is_q)
        ctx = Context(cond, rows, lib, cand, extra={"val_ik14": pool})
        pred.prepare(ctx)  # masks depositor flags of pool structures under c2
        if aidx is not None:
            aidx.set_mask(lib, None if cond == "c1" else pool)
        t1, n_pos = time.time(), 0
        for i, q in enumerate(queries, 1):
            if (cond, q.qid) in done:
                continue
            spectra = [pred.lib.spectrum(r) for r in q.rows]
            cnd = fz.candidates(
                q.precursor_mz,
                q.adducts,
                spectra,
                pred.lib.mode[q.rows],
                pred.ce[q.rows],
                pred.inst[q.rows],
            )
            if not len(cnd):
                continue
            answer = set(std_of.get(q.ik14, [])) | {q.ik14}
            label = cnd.ik14.isin(answer).to_numpy()
            n_pos += int(label.any())
            parts.append(
                cnd.drop(columns=["smiles"]).assign(
                    label=label.astype(np.int8), qid=q.qid, split=q.split, condition=cond
                )
            )
            if i % 25 == 0:
                flush()  # checkpoint: a killed run loses at most 25 queries (--resume)
            if i % PROGRESS_EVERY == 0:
                el = time.time() - t1
                print(
                    f"  {cond} {i}/{len(queries)} ({el / i:.2f} s/query, answer in window"
                    f" {n_pos}/{i})",
                    flush=True,
                )
        print(f"[{cond}] answer in window for {n_pos}/{len(queries)} queries", flush=True)

    flush()
    df = pd.read_parquet(parts_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(
        f"{len(df)} rows, {df.label.sum()} positives, {df.groupby(['condition', 'qid']).ngroups}"
        f" groups -> {args.out} ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()

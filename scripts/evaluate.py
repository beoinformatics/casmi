"""Validation harness: MRR@25 per validation split x simulated class (c1/c2/c3), plus blends.

    python scripts/evaluate.py --predictor mass_popularity
    python scripts/evaluate.py --predictor mass_popularity --splits np_tune --conditions c2

Simulated classes (see casmi/splits.py):
  c1  library = train + reference spectra of validation structures; candidate DB complete
  c2  library = train only; candidate DB still contains the validation structures
  c3  like c2, but validation structures are also removed from the candidate DB

Until the Phase 2 DB exists, the candidate DB stand-in is "all train structures".

Predictors implement ``prepare(ctx)`` and ``predict(query) -> list[str]`` (best first).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import chem, metric, splits

CONDITIONS = ("c1", "c2", "c3")


@dataclass
class Query:
    qid: str
    split: str
    ik14: str
    smiles: str  # answer (not visible to predictors by convention)
    rows: np.ndarray  # row indices into train.parquet (spectra of this query)
    precursor_mz: np.ndarray
    adducts: list[str]


@dataclass
class Context:
    condition: str
    rows: pd.DataFrame  # all train rows (scalar columns), file order
    library: np.ndarray  # bool mask over rows: spectra usable as reference library
    candidates: pd.DataFrame  # ik14, smiles, mass (sorted by mass)
    extra: dict = field(default_factory=dict)


def build_queries(rows, assign, struct) -> list[Query]:
    q = np.flatnonzero(assign.is_query.to_numpy())
    code = {v: k for k, v in splits.SPLIT_CODES.items()}
    smi_of = rows.drop_duplicates("ik14").set_index("ik14").normalized_smiles
    out = []
    for ik, idx in pd.Series(q).groupby(rows.ik14.to_numpy()[q]):
        idx = idx.to_numpy()
        out.append(
            Query(
                qid=f"q_{ik}",
                split=code[int(assign.split.iat[idx[0]])],
                ik14=ik,
                smiles=smi_of[ik],
                rows=idx,
                precursor_mz=rows.precursor_mz.to_numpy()[idx],
                adducts=rows.adduct.to_numpy()[idx].tolist(),
            )
        )
    return out


def build_context(condition, rows, assign) -> Context:
    split = assign.split.to_numpy()
    junk = assign.junk.to_numpy()
    is_val = split != 0
    lib = (~is_val) & ~junk
    if condition == "c1":
        lib |= is_val & ~assign.is_query.to_numpy() & ~junk
    cand = rows.drop_duplicates("ik14")[["ik14", "normalized_smiles", "mass"]]
    cand = cand.rename(columns={"normalized_smiles": "smiles"})
    if condition == "c3":
        cand = cand[~cand.ik14.isin(set(rows.ik14[is_val]))]
    cand = cand.sort_values("mass", kind="stable").reset_index(drop=True)
    return Context(condition, rows, lib, cand, extra={"val_ik14": set(rows.ik14[is_val])})


# ---------------------------------------------------------------- trivial predictors


class MassPopularity:
    """Candidates within +-ppm of the query neutral mass, ranked by #library spectra."""

    def __init__(self, ppm: float = 10.0):
        self.ppm = ppm

    def prepare(self, ctx: Context) -> None:
        counts = ctx.rows.ik14[ctx.library].value_counts()
        self.cand = ctx.candidates.assign(n=ctx.candidates.ik14.map(counts).fillna(0).to_numpy())
        self.mass = self.cand.mass.to_numpy()

    def predict(self, q: Query) -> list[str]:
        m = float(
            np.median(
                [chem.neutral_mass(mz, a) for mz, a in zip(q.precursor_mz, q.adducts, strict=True)]
            )
        )
        lo, hi = np.searchsorted(self.mass, [m * (1 - self.ppm * 1e-6), m * (1 + self.ppm * 1e-6)])
        win = self.cand.iloc[lo:hi]
        return win.sort_values("n", ascending=False, kind="stable").smiles.head(25).tolist()


class LibraryCosine:
    """Phase 3 (a): spectral library search by structure mass window + greedy cosine;
    remaining slots filled by MassPopularity."""

    def __init__(self, ppm: float = 10.0, tol: float = 0.01, library: str = "artifacts/library"):
        from casmi.candidates.library import SpectralLibrary

        self.ppm, self.tol = ppm, tol
        self.lib = SpectralLibrary(library)
        self.fallback = MassPopularity(ppm)

    def prepare(self, ctx: Context) -> None:
        self.lib.set_mask(ctx.library)
        self.fallback.prepare(ctx)
        self.smiles_of = dict(zip(ctx.candidates.ik14, ctx.candidates.smiles, strict=True))

    def predict(self, q: Query) -> list[str]:
        m = float(
            np.median(
                [chem.neutral_mass(mz, a) for mz, a in zip(q.precursor_mz, q.adducts, strict=True)]
            )
        )
        spectra = [self.lib.spectrum(r) for r in q.rows]
        modes = self.lib.mode[q.rows]
        scores = self.lib.score_structures(spectra, modes, m, ppm=self.ppm, tol=self.tol)
        out = [self.smiles_of[k] for k in scores.index if k in self.smiles_of]
        seen = set(out)
        for s in self.fallback.predict(q):
            if len(out) >= 25:
                break
            if s not in seen:
                out.append(s)
                seen.add(s)
        return out[:25]


class Baseline:
    """Phase 3 baseline (casmi.candidates.baseline) on the real candidate DB. In c3 the
    validation structures (all their standard IK14s) are removed from the DB."""

    def __init__(
        self, db: str = "artifacts/db/candidates.parquet", library: str = "artifacts/library", **cfg
    ):
        from casmi.candidates.baseline import BaselineConfig, BaselineRanker
        from casmi.candidates.db import CandidateDB
        from casmi.candidates.library import SpectralLibrary

        self.lib = SpectralLibrary(library)
        st = pd.read_parquet(Path(library) / "structures.parquet")
        self.ranker = BaselineRanker(self.lib, CandidateDB(db), st, BaselineConfig(**cfg))

    def prepare(self, ctx: Context) -> None:
        self.lib.set_mask(ctx.library)
        ex = set()
        if ctx.condition == "c3":
            for k in ctx.extra["val_ik14"]:
                ex.update(self.ranker.std_of.get(k, []))
        self.ranker.exclude_std = ex

    def predict(self, q: Query) -> list[str]:
        spectra = [self.lib.spectrum(r) for r in q.rows]
        out, _ = self.ranker.rank(q.precursor_mz, q.adducts, spectra, self.lib.mode[q.rows])
        return out


class Learned(Baseline):
    """Phase 4: baseline library hits, then DB-window candidates ranked by the contrastive model."""

    def __init__(
        self,
        model: str = "artifacts/models/tiny",
        fp: str = "artifacts/db/fp_morgan2_2048.npy",
        train: str = "data/raw/train.parquet",
        **cfg,
    ):
        super().__init__()
        from casmi.candidates.learned import (
            LearnedConfig,
            LearnedRanker,
            ce_instrument_columns,
            load_model,
        )

        net, _ = load_model(model)
        self.learned = LearnedRanker(
            self.ranker, np.load(fp, mmap_mode="r"), net, LearnedConfig(**cfg)
        )
        self.ce, self.inst = ce_instrument_columns(train)

    def predict(self, q: Query) -> list[str]:
        spectra = [self.lib.spectrum(r) for r in q.rows]
        out, _ = self.learned.rank(
            q.precursor_mz,
            q.adducts,
            spectra,
            self.lib.mode[q.rows],
            self.ce[q.rows],
            self.inst[q.rows],
        )
        return out


PREDICTORS = {
    "learned": Learned,
    "mass_popularity": MassPopularity,
    "library_cosine": LibraryCosine,
    "baseline": Baseline,
}


# ---------------------------------------------------------------- evaluation


def evaluate(predictor, queries, rows, assign, conditions) -> dict:
    results = {}
    for cond in conditions:
        ctx = build_context(cond, rows, assign)
        t0 = time.time()
        predictor.prepare(ctx)
        t_prep = time.time() - t0
        preds, t0 = {}, time.time()
        for q in queries:
            g = predictor.predict(q)
            preds[q.qid] = ";".join(g) if g else "C"  # metric requires >= 1 guess
        t_pred = (time.time() - t0) / max(len(queries), 1)
        sol = pd.DataFrame(
            {"molecule_id": [q.qid for q in queries], "smiles": [q.smiles for q in queries]}
        )
        sub = pd.DataFrame({"molecule_id": list(preds), "smiles": list(preds.values())})
        rr = metric.reciprocal_ranks(sol, sub)
        # c1 is only meaningful where the structure actually has reference spectra
        has_ref = set(rows.ik14[ctx.library & (assign.split.to_numpy() != 0)])
        for q in queries:
            results.setdefault(q.split, {}).setdefault(cond, []).append(
                (rr[q.qid], q.ik14 in has_ref)
            )
        results.setdefault("_timing", {})[cond] = {"prepare_s": t_prep, "s_per_query": t_pred}
        by_split = {}
        for q in queries:
            by_split.setdefault(q.split, []).append(rr[q.qid])
        print(
            f"[{cond} done] "
            + "  ".join(f"{k}={np.mean(v):.4f}" for k, v in by_split.items())
            + f"  ({t_pred * 1e3:.0f} ms/query)",
            flush=True,
        )
    return results


def summarise(results) -> pd.DataFrame:
    recs = []
    for split, by_cond in results.items():
        if split.startswith("_"):
            continue
        rec = {"split": split}
        for cond, vals in by_cond.items():
            rr = np.array([v[0] for v in vals])
            ref = np.array([v[1] for v in vals])
            rec["n"] = len(rr)
            if cond == "c1":
                rec["c1"] = rr[ref].mean() if ref.any() else np.nan
                rec["c1_n"] = int(ref.sum())
            else:
                rec[cond] = rr.mean()
        rec["blend"] = np.nanmean([rec.get(c, np.nan) for c in CONDITIONS])
        recs.append(rec)
    order = {s: i for i, s in enumerate(splits.VAL_SPLITS)}
    return pd.DataFrame(recs).sort_values("split", key=lambda s: s.map(order))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", default="mass_popularity", choices=sorted(PREDICTORS))
    ap.add_argument("--splits", nargs="*", default=list(splits.VAL_SPLITS))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--out", default="artifacts/eval")
    ap.add_argument(
        "--cfg", default="", help='predictor kwargs as JSON, e.g. {"hit_threshold": 0.6}'
    )
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    info = json.loads((sd / "info.json").read_text())
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    kw = json.loads(args.cfg) if args.cfg else {}
    res = evaluate(PREDICTORS[args.predictor](**kw), queries, rows, assign, args.conditions)
    table = summarise(res)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for cond, t in res["_timing"].items():
        print(f"{cond}: prepare {t['prepare_s']:.1f}s, {t['s_per_query'] * 1e3:.1f} ms/query")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "predictor": args.predictor,
        "split_config_hash": info["config_hash"],
        "table": table.to_dict(orient="records"),
        "timing": res["_timing"],
    }
    payload["cfg"] = kw
    (out / f"{args.predictor}{args.tag}.json").write_text(
        json.dumps(payload, indent=2, default=float)
    )


if __name__ == "__main__":
    main()

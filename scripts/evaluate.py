"""Validation harness: MRR@25 per validation split x simulated class (c1/c2/c3), plus blends.

    python scripts/evaluate.py --predictor mass_popularity
    python scripts/evaluate.py --predictor mass_popularity --splits np_tune --conditions c2
    python scripts/evaluate.py --predictor combined --workers 6   # fork after prepare()

Simulated classes (see casmi/splits.py):
  c1  library = train + reference spectra of validation structures; candidate DB complete
  c2  library = train only; candidate DB still contains the validation structures
  c3  like c2, but validation structures are also removed from the candidate DB
  c2e like c2, but a validation structure stays in the DB only if PubChem/COCONUT has it (the
      train safety net is removed: hidden-test class-2 compounds are never in train)

Until the Phase 2 DB exists, the candidate DB stand-in is "all train structures".

Predictors implement ``prepare(ctx)`` and ``predict(query) -> list[str]`` (best first).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import chem, metric, splits

CONDITIONS = ("c1", "c2", "c3")
# Harder conditions (approved 2026-11-14), closer to the hidden test:
#   c1s  class 1 with sparse references: <= 2 reference spectra per validation structure
#   c2h  class 2 scored only on doc-poor structures (in PubChem/COCONUT, n_pmid == 0)
#   c2e  class 2 with the truth in the DB only if an external source (PubChem/COCONUT) has it:
#        hidden-test class-2 compounds are not in train, so the train safety net is removed for
#        the held-out structures (2026-11-16; on the 2.84M DB 47 % of nplib truths were train-only)
HARD_CONDITIONS = ("c1s", "c2h", "c3")
#   c1x  hidden-test class 1: no train spectra of the structure in the library (as c2), but its
#        spectra in the *external* libraries (predictor cfg library_extra) stay; scored on the
#        structures that have such spectra
ALL_CONDITIONS = ("c1", "c2", "c3", "c1s", "c2h", "c2e", "c1x")
CONTEXT_OF = {"c2h": "c2"}  # c2h reuses c2 predictions; only the scored subset differs
SPARSE_REFS = 2
PROGRESS_EVERY = 250


# stand-in test.parquet: molecules with 1, 2, ..., 9 spectra (400 molecules, 1,213 spectra)
TEST_SPECTRA_COUNTS = [55, 97, 99, 106, 24, 14, 2, 2, 1]


@dataclass
class Query:
    qid: str
    split: str
    ik14: str
    smiles: str  # answer (not visible to predictors by convention)
    rows: np.ndarray  # row indices into train.parquet (spectra of this query)
    precursor_mz: np.ndarray
    adducts: list[str]
    doc_poor: bool = False  # in PubChem/COCONUT but no literature (for c2h)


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
    if condition == "c1s":
        ref = np.flatnonzero(is_val & ~assign.is_query.to_numpy() & ~junk)
        rng = np.random.default_rng(0)
        ref = ref[rng.permutation(len(ref))]
        keep = pd.Series(ref).groupby(rows.ik14.to_numpy()[ref]).head(SPARSE_REFS).to_numpy()
        lib[keep] = True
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
        self,
        db: str = "artifacts/db/candidates.parquet",
        library: str = "artifacts/library",
        library_extra=(),
        db_keep=(),
        **cfg,
    ):
        """``db_keep``: keep only DB rows with any of these flags (CandidateDB.restrict).
        ``library_extra``: external library dirs (scripts/build_external_library.py) searched
        next to the train library; their spectra of held-out structures are removed under every
        condition except c1/c1s/c1x."""
        from casmi.candidates.baseline import BaselineConfig, BaselineRanker
        from casmi.candidates.db import CandidateDB
        from casmi.candidates.library import SpectralLibrary, load_structures

        self.lib = SpectralLibrary(library, extra=tuple(library_extra))
        st = load_structures(library, tuple(library_extra))
        cdb = CandidateDB(db)
        if db_keep:
            print(f"candidate pool {list(db_keep)}: {cdb.restrict(list(db_keep)):,} rows")
        self.ranker = BaselineRanker(self.lib, cdb, st, BaselineConfig(**cfg))

    def external_std(self, std_ik14s: set[str], db_path: str = "") -> set[str]:
        """Standard IK14s among ``std_ik14s`` that an external source (PubChem/COCONUT) holds."""
        import pyarrow.parquet as pq

        t = pq.read_table(
            db_path or self.ranker.db.path,
            columns=["ik14", "in_pubchem", "in_coconut"],
            filters=[("ik14", "in", sorted(std_ik14s))],
        ).to_pandas()
        return set(t.ik14[t.in_pubchem | t.in_coconut])

    def prepare(self, ctx: Context) -> None:
        public = ctx.condition in ("c1", "c1s", "c1x")
        self.lib.set_mask(ctx.library, exclude_extra_ik14=None if public else ctx.extra["val_ik14"])
        self.apply_condition(self.ranker, ctx)

    def apply_condition(self, base, ctx: Context) -> None:
        """Set ``base`` (a BaselineRanker over some DB)'s truth exclusion and flag masking for the
        condition; c2e asks *that* DB whether an external source holds the truth."""
        public = ctx.condition in ("c1", "c1s", "c1x")
        ex, mask = set(), set()
        val_std = {s for k in ctx.extra["val_ik14"] for s in base.std_of.get(k, [])}
        ext = self.external_std(val_std, base.db.path) if ctx.condition == "c2e" else set()
        for k in ctx.extra["val_ik14"]:
            std = base.std_of.get(k, [])
            if ctx.condition == "c3":
                ex.update(std)
            if ctx.condition == "c2e":  # keep the truth only where an external source has it
                ex.update(s for s in std if s not in ext)
            if not public:  # no public spectra -> no deposit flags
                mask.update(std)
        base.exclude_std = ex
        base.mask_spectral_std = mask
        if ctx.condition == "c2e":
            val = ctx.extra["val_ik14"]
            n = sum(any(s in ext for s in base.std_of.get(k, [])) for k in val)
            print(
                f"c2e: {n}/{len(val)} validation structures have an external source"
                f" ({Path(base.db.path).parent.name})",
                flush=True,
            )

    def predict(self, q: Query) -> list[str]:
        spectra = [self.lib.spectrum(r) for r in q.rows]
        out, _ = self.ranker.rank(q.precursor_mz, q.adducts, spectra, self.lib.mode[q.rows])
        return out


class Learned(Baseline):
    """Phase 4: baseline library hits, then DB-window candidates ranked by the contrastive model."""

    def __init__(
        self,
        model: str = "artifacts/models/tiny",
        fp: str = "",
        train: str = "data/raw/train.parquet",
        db: str = "artifacts/db/candidates.parquet",
        library: str = "artifacts/library",
        library_extra=(),
        dump_candidates: str = "",
        **cfg,
    ):
        """``fp`` defaults to the fingerprints next to ``db`` (chunked store or .npy).
        ``dump_candidates``: parquet path; the ranked DB window (top 30) of every query and
        condition is recorded there (scripts/bench_feature.py)."""
        db_keep = cfg.pop("db_keep", ())
        super().__init__(db=db, library=library, library_extra=library_extra, db_keep=db_keep)
        self.dump_path, self.dump_rows, self._cond = dump_candidates, [], ""
        from casmi.candidates.fpstore import fp_path, load_fp
        from casmi.candidates.learned import (
            LearnedConfig,
            LearnedRanker,
            ce_instrument_columns,
            load_model,
        )

        fwd_model = cfg.pop("fwd_model", "")
        proton_model = cfg.pop("proton_model", "")
        cleave_model = cfg.pop("cleave_model", "")
        subform_model = cfg.pop("subform_model", "")
        model2 = cfg.pop("model2", "")  # second scoring model (equal-weight z-sum)
        ensemble = cfg.pop("model_ensemble", [])  # extra first-stage models (z-mean)
        # AnalogIndex dir for the analog vote / analog-derived candidates (cfg vote_weight,
        # generate); masked per condition like the library (prepare)
        analog_vote = cfg.pop("analog_vote", "")
        analog_exact = cfg.pop("analog_exact", 300)
        cfg_diag = cfg.pop("diag_windows", "")  # parquet path: full scored windows (diagnostics)
        # parquet path: per-query library-search record (best cosine, hits, whether the top hit
        # is the truth) for class-detection diagnostics (2026-11-24)
        self.qinfo_path = cfg.pop("query_info", "")
        self.cache_lib_path, self.cache_lib_rows = cfg.pop("cache_lib", ""), []
        self._spectrum_each = bool(cfg.pop("spectrum_each", False))
        self.qinfo_rows = []
        # diag: classic greedy fragment assignment (MetFrag-style) for every window candidate
        diag_frag = cfg.pop("diag_frag", False)
        # top-k rescorers as in the Kaggle pipeline (casmi.pipeline.attach_rescorers); paths are
        # relative to artifacts/ like the pipeline cfg (build/cfg_026c.json)
        phys = {
            k: cfg.pop(k)
            for k in ("learned_physics", "formula_word", "barriers", "bond_table", "variants",
                      "lp_max_heavy", "learned_physics_adduct", "trust_ranker",
                      "analog_ranker")  # fmt: skip
            if k in cfg
        }
        if "rerank_adducts" in cfg:
            cfg["rerank_adducts"] = tuple(cfg["rerank_adducts"])
        lcfg = LearnedConfig(**cfg)
        fwd = frag = proton = None
        if lcfg.fwd_weight > 0 and fwd_model:
            from casmi.models.cleavage import ForwardScorer

            fwd = ForwardScorer(fwd_model)
        self.ffm = None
        if proton_model:
            from casmi.models.proton import ProtonScorer

            proton = ProtonScorer(proton_model)
            if cleave_model:
                from casmi.models.ffm import FactorisedForward
                from casmi.models.proton import CleavageProbScorer

                self.ffm = FactorisedForward(proton, CleavageProbScorer(cleave_model))
        if lcfg.frag_weight > 0 or proton is not None:
            from casmi.fragment import FragmentScorer

            frag = FragmentScorer(cache_size=2048, proton=proton)
        net, _ = load_model(model)
        fps = load_fp(fp or fp_path(Path(db).parent))
        if len(fps) != len(self.ranker.db):
            raise ValueError(f"{len(fps):,} fingerprints vs {len(self.ranker.db):,} DB rows")
        self.learned = LearnedRanker(self.ranker, fps, net, lcfg, fwd=fwd, frag=frag)
        if model2:
            self.learned.second = load_model(model2)[0]
        self.learned.ensemble = [load_model(x)[0] for x in ensemble]
        if lcfg.physics_weight > 0 or lcfg.physics2_weight > 0:
            from casmi.pipeline import attach_rescorers

            attach_rescorers(self.learned, Path("artifacts"), phys)
        if analog_vote:
            from casmi.candidates.analog import AnalogConfig, AnalogIndex

            acfg = AnalogConfig(exact_top_rows=analog_exact)
            self.learned.analog = AnalogIndex(analog_vote, acfg)
            if self.learned.analog.n_lib_rows != len(self.lib.meta):
                raise ValueError(
                    f"analog index {self.learned.analog.n_lib_rows:,} rows vs library"
                    f" {len(self.lib.meta):,}"
                )
        if subform_model:
            from casmi.candidates.subform_scorer import SubformScorer

            self.learned.subform = SubformScorer(subform_model)
        if self.cache_lib_path:  # score cache: library cosines (+ hits kept in diag windows)
            self.learned.cache_mode = True
        self.learned.spectrum_each = self._spectrum_each
        self.diag_path, self.diag_rows = cfg_diag, []
        if cfg_diag:
            self.learned.diag = True
        if diag_frag:
            from casmi.fragment import FragmentConfig, FragmentScorer

            self.learned.diag_frag = {
                "frag1": FragmentScorer(FragmentConfig(max_depth=1), cache_size=2048),
                "frag2": FragmentScorer(cache_size=256),  # depth-2 tables are ~MBs
            }
        if dump_candidates:
            self.learned.dump_top = 30
        self.ce, self.inst = ce_instrument_columns(train)

    def prepare(self, ctx: Context) -> None:
        super().prepare(ctx)
        self._cond = ctx.condition
        if self.learned.analog is not None:
            public = ctx.condition in ("c1", "c1s", "c1x")
            self.learned.analog.set_mask(ctx.library, None if public else ctx.extra["val_ik14"])

    def predict(self, q: Query) -> list[str]:
        spectra = [self.lib.spectrum(r) for r in q.rows]
        out, info = self.learned.rank(
            q.precursor_mz,
            q.adducts,
            spectra,
            self.lib.mode[q.rows],
            self.ce[q.rows],
            self.inst[q.rows],
        )
        if self.diag_path and self.learned.diag_win is not None:
            w = self.learned.diag_win
            answer = set(self.ranker.std_of.get(q.ik14, [])) | {q.ik14}
            self.diag_rows.append(
                w.assign(qid=q.qid, split=q.split, cond=self._cond, is_answer=w.ik14.isin(answer))
            )
            self.learned.diag_win = None
            if len(self.diag_rows) % 25 == 0:  # interim results: <path>.partial.parquet
                part = Path(self.diag_path).with_suffix(".partial.parquet")
                pd.concat(self.diag_rows, ignore_index=True).to_parquet(part, index=False)
        if self.cache_lib_path and self.learned.cache_lib is not None:
            c = pd.DataFrame(self.learned.cache_lib, columns=["ik14", "spec", "lib_row", "cos"])
            lib = self.learned.base.lib
            r = c.lib_row.to_numpy(dtype=np.int64)  # empty when no library spectra in the window
            c = c.assign(
                qid=q.qid, split=q.split, src=lib.src[r], adduct=lib.meta.adduct.to_numpy()[r],
                extra=lib.is_extra[r], train_row=np.where(lib.is_extra[r], -1, r),
            )  # fmt: skip
            tr = np.where(c.extra, 0, c.train_row)  # main library rows = train rows
            c["ce"] = np.where(c.extra, np.nan, np.asarray(self.ce, float)[tr])  # -1 unknown
            c["instrument"] = np.where(c.extra, "", np.asarray(self.inst).astype(str)[tr])
            self.cache_lib_rows.append(c)
            if len(self.cache_lib_rows) % 25 == 0:
                part = Path(self.cache_lib_path).with_suffix(".partial.parquet")
                pd.concat(self.cache_lib_rows, ignore_index=True).to_parquet(part, index=False)
        if self.qinfo_path:
            answer = set(self.ranker.std_of.get(q.ik14, [])) | {q.ik14}
            top = info.get("lib_top", [])
            ranks = [i for i, smi in enumerate(out, 1) if chem.inchikey14(smi) in answer]
            self.qinfo_rows.append(
                {
                    "qid": q.qid,
                    "split": q.split,
                    "cond": self._cond,
                    "n_spectra": len(q.rows),
                    "n_hits": info.get("n_hits", 0),
                    "n_lib": info.get("n_lib", 0),
                    "best_cos": info.get("best_cos", float("nan")),
                    "top_is_answer": bool(top) and top[0][0] in answer,
                    # truth's own library score (NaN if it has no usable reference spectra)
                    "answer_cos": next((c for k, c in top if k in answer), float("nan")),
                    "rank": ranks[0] if ranks else 0,
                }
            )
            if len(self.qinfo_rows) % 25 == 0:
                part = Path(self.qinfo_path).with_suffix(".partial.parquet")
                pd.DataFrame(self.qinfo_rows).to_parquet(part, index=False)
        if self.dump_path and "top" in info:
            answer = set(self.ranker.std_of.get(q.ik14, [])) | {q.ik14}
            for r, (smi, sc, ik) in enumerate(info["top"], 1):
                self.dump_rows.append(
                    (q.qid, q.split, self._cond, r, smi, sc, ik, ik in answer, len(q.rows))
                )
        return out

    def write_dump(self) -> None:
        if getattr(self, "cache_lib_path", "") and self.cache_lib_rows:
            pd.concat(self.cache_lib_rows, ignore_index=True).to_parquet(
                self.cache_lib_path, index=False
            )
        if getattr(self, "qinfo_path", "") and self.qinfo_rows:
            pd.DataFrame(self.qinfo_rows).to_parquet(self.qinfo_path, index=False)
        if getattr(self, "diag_path", "") and self.diag_rows:
            pd.concat(self.diag_rows, ignore_index=True).to_parquet(self.diag_path, index=False)
        if self.dump_path and self.dump_rows:
            cols = [
                "qid",
                "split",
                "condition",
                "rank",
                "smiles",
                "score",
                "ik14",
                "is_answer",
                "n_spectra",
            ]
            Path(self.dump_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(self.dump_rows, columns=cols).to_parquet(self.dump_path, index=False)
            print(f"candidate dump: {len(self.dump_rows):,} rows -> {self.dump_path}", flush=True)


class Fusion(Learned):
    """Phase 5: LightGBM reranker over library + model + documentation + fragmentation features."""

    def __init__(
        self,
        fusion: str = "artifacts/models/fusion",
        frag_top_k: int = 20,
        analog: str = "",
        fusion_prior: float = 0.0,
        analog_exact: int = 0,
        generate: bool = False,
        tier2_db: str = "",
        tier2_slots=(2, 4, 6),
        tier2_gate: float = 0.9,
        **kw,
    ):
        """``analog``: AnalogIndex dir built over this predictor's library layout (train + the
        same ``library_extra``); its spectra are masked per condition like the library.
        ``tier2_db``: candidates.parquet of the big tier (casmi.candidates.tiered)."""
        super().__init__(**kw)
        from casmi.fusion import FusionConfig, FusionFeaturizer, FusionRanker

        self.aidx = None
        if analog:
            from casmi.candidates.analog import AnalogIndex

            self.aidx = AnalogIndex(analog)
            if self.aidx.n_lib_rows != len(self.lib.meta):
                raise ValueError(
                    f"analog index covers {self.aidx.n_lib_rows:,} library rows, the library has"
                    f" {len(self.lib.meta):,}: build it with the same --extra libraries"
                )
        fcfg = FusionConfig(
            frag_top_k=frag_top_k,
            prior_weight=fusion_prior,
            analog_exact_rows=analog_exact,
            generate=generate,
            diversity=kw.get("diversity", 0.0),
        )
        # share the learned ranker's (bounded, proton-aware) fragment scorer
        fz = FusionFeaturizer(
            self.learned, fcfg, fragment=self.learned.frag, analog=self.aidx, ffm=self.ffm
        )
        self.fusion = FusionRanker.load(fz, fusion)
        self.tier2_base = None
        if tier2_db:
            from casmi.candidates.baseline import BaselineRanker
            from casmi.candidates.db import CandidateDB
            from casmi.candidates.fpstore import fp_path, load_fp
            from casmi.candidates.learned import LearnedRanker
            from casmi.candidates.tiered import TierConfig, TieredRanker

            db2 = CandidateDB(tier2_db)
            fp2 = load_fp(fp_path(Path(tier2_db).parent))
            if len(fp2) != len(db2):
                raise ValueError(f"tier 2: {len(fp2):,} fingerprints vs {len(db2):,} DB rows")
            r = self.ranker
            self.tier2_base = BaselineRanker(r.lib, db2, r.structures, r.cfg)
            t2cfg = replace(self.learned.cfg, fwd_weight=0.0, frag_weight=0.0)
            t2 = LearnedRanker(self.tier2_base, fp2, self.learned.model, t2cfg)
            tcfg = TierConfig(slots=tuple(tier2_slots), gate_cos=tier2_gate)
            self.fusion = TieredRanker(self.fusion, t2, tcfg)
            print(f"tier 2: {tier2_db} ({len(db2):,} structures), {tcfg}", flush=True)

    def prepare(self, ctx: Context) -> None:
        super().prepare(ctx)
        if self.tier2_base is not None:
            self.apply_condition(self.tier2_base, ctx)
        if self.aidx is not None:
            public = ctx.condition in ("c1", "c1s", "c1x")
            self.aidx.set_mask(ctx.library, None if public else ctx.extra["val_ik14"])

    def predict(self, q: Query) -> list[str]:
        spectra = [self.lib.spectrum(r) for r in q.rows]
        out, _ = self.fusion.rank(
            q.precursor_mz,
            q.adducts,
            spectra,
            self.lib.mode[q.rows],
            self.ce[q.rows],
            self.inst[q.rows],
        )
        return out


class Combined(Baseline):
    """Ranker v2: library hits, then DB-window candidates by analog vote + prior."""

    def __init__(
        self, analog: str = "artifacts/analog", db: str = "artifacts/db/candidates.parquet", **cfg
    ):
        super().__init__(db=db)
        from casmi.candidates.analog import AnalogIndex
        from casmi.candidates.combined import CombinedConfig, CombinedRanker

        self.aidx = AnalogIndex(analog)
        self.comb = CombinedRanker(self.ranker, self.aidx, CombinedConfig(**cfg))

    def prepare(self, ctx: Context) -> None:
        super().prepare(ctx)
        self.aidx.set_mask(ctx.library)

    def predict(self, q: Query) -> list[str]:
        spectra = [self.lib.spectrum(r) for r in q.rows]
        out, _ = self.comb.rank(q.precursor_mz, q.adducts, spectra, self.lib.mode[q.rows])
        return out


PREDICTORS = {
    "combined": Combined,
    "fusion": Fusion,
    "learned": Learned,
    "mass_popularity": MassPopularity,
    "library_cosine": LibraryCosine,
    "baseline": Baseline,
}


# ---------------------------------------------------------------- evaluation


_PRED = None  # the prepared predictor, inherited by forked workers


def _predict_one(q: Query) -> tuple[str, str]:
    g = _PRED.predict(q)
    return q.qid, ";".join(g) if g else "C"  # metric requires >= 1 guess


def run_predictions(predictor, queries, workers: int = 1) -> dict:
    """qid -> guesses. With workers > 1 the loop is forked *after* prepare(), so the loaded
    library, DB and index are shared copy-on-write instead of being reloaded per worker."""
    global _PRED
    _PRED = predictor
    if workers > 1 and "torch" in sys.modules:
        # Forking after torch has started its OpenMP pool deadlocks the children (observed:
        # a 2-worker learned-model run sat at 0 % CPU for an hour). Fall back to one worker.
        print("torch is loaded: forked workers would deadlock, using --workers 1", flush=True)
        workers = 1
    if workers <= 1:
        it = map(_predict_one, queries)
    else:
        import multiprocessing as mp

        pool = mp.get_context("fork").Pool(workers)
        it = pool.imap_unordered(_predict_one, queries, chunksize=8)
    out, t0, n = {}, time.time(), len(queries)
    for i, (qid, g) in enumerate(it, 1):
        out[qid] = g
        if i % PROGRESS_EVERY == 0 and i < n:
            el = time.time() - t0
            print(f"  {i}/{n} queries, {el:.0f}s, ETA {el / i * (n - i):.0f}s", flush=True)
    if workers > 1:
        pool.close()
        pool.join()
    return out


def evaluate(
    predictor, queries, rows, assign, conditions, workers: int = 1, max_rank: int = 25
) -> dict:
    results, cache = {}, {}
    for cond in conditions:
        cc = CONTEXT_OF.get(cond, cond)
        ctx = build_context(cc, rows, assign)
        t0 = time.time()
        if cc in cache:
            preds, t_prep, t_pred = cache[cc]
        else:
            predictor.prepare(ctx)
            t_prep = time.time() - t0
            t0 = time.time()
            preds = run_predictions(predictor, queries, workers)
            t_pred = (time.time() - t0) / max(len(queries), 1)
            cache[cc] = (preds, t_prep, t_pred)
        sol = pd.DataFrame(
            {"molecule_id": [q.qid for q in queries], "smiles": [q.smiles for q in queries]}
        )
        sub = pd.DataFrame({"molecule_id": list(preds), "smiles": list(preds.values())})
        rr = metric.reciprocal_ranks(sol, sub, max_rank=max_rank)
        for q in queries:  # per-query rank of the truth (0 = not in the first max_rank)
            results.setdefault("_ranks", {}).setdefault(q.split, {}).setdefault(cond, []).append(
                int(round(1 / rr[q.qid])) if rr[q.qid] > 0 else 0
            )
        # c1 is only meaningful where the structure actually has reference spectra
        has_ref = set(rows.ik14[ctx.library & (assign.split.to_numpy() != 0)])
        if cond == "c1x":  # scored where an external library has spectra of the structure
            lib = getattr(predictor, "lib", None)
            has_ref = set(lib.ik14_arr[lib.is_extra]) if lib is not None else set()
            has_ref &= ctx.extra["val_ik14"]
        for q in queries:
            flag = q.doc_poor if cond == "c2h" else q.ik14 in has_ref
            results.setdefault(q.split, {}).setdefault(cond, []).append((rr[q.qid], flag))
            results.setdefault("_flags", {}).setdefault(q.split, {}).setdefault(cond, []).append(
                bool(flag)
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


def doc_flags(split_dir: Path, db_path: str) -> dict:
    """metric ik14 -> doc_poor (in PubChem/COCONUT via any standard IK14, and no literature).
    Cached in <split_dir>/val_doc.parquet."""
    cache = split_dir / "val_doc.parquet"
    if cache.exists():
        d = pd.read_parquet(cache)
        return dict(zip(d.ik14, d.doc_poor, strict=True))
    import pyarrow.parquet as pq

    st = pd.read_parquet("artifacts/library/structures.parquet")
    val = set(pd.read_parquet(split_dir / "structures.parquet").ik14)
    st = st[st.ik14.isin(val)]
    t = pq.read_table(
        db_path,
        columns=["ik14", "in_pubchem", "in_coconut", "n_pmid"],
        filters=[("ik14", "in", st.std_ik14.unique().tolist())],
    ).to_pandas()
    t["ext"] = t.in_pubchem | t.in_coconut
    m = st.merge(t, left_on="std_ik14", right_on="ik14", how="left", suffixes=("", "_db"))
    g = m.groupby("ik14").agg(ext=("ext", "max"), n_pmid=("n_pmid", "max")).reset_index()
    g["doc_poor"] = g.ext.fillna(False).astype(bool) & (g.n_pmid.fillna(0) == 0)
    g[["ik14", "doc_poor"]].to_parquet(cache, index=False)
    return dict(zip(g.ik14, g.doc_poor, strict=True))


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
            if cond in ("c1", "c1s", "c1x", "c2h"):  # scored on the flagged subset only
                rec[cond] = rr[ref].mean() if ref.any() else np.nan
                rec[f"{cond}_n"] = int(ref.sum())
            else:
                rec[cond] = rr.mean()
        rec["blend"] = np.nanmean([rec.get(c, np.nan) for c in CONDITIONS])
        if any(c in by_cond for c in ("c1s", "c2h")):
            rec["blend_hard"] = np.nanmean([rec.get(c, np.nan) for c in HARD_CONDITIONS])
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
    ap.add_argument("--shard", default="", help="i/n: process queries i::n (parallel shards)")
    ap.add_argument("--workers", type=int, default=1, help="forked prediction workers")
    ap.add_argument(
        "--max-queries-per-split", type=int, default=0, help="evenly spaced subsample (0 = all)"
    )
    ap.add_argument(
        "--max-rank", type=int, default=25, help="score MRR@k; with cfg n_out >= k, recall@k study"
    )
    ap.add_argument(
        "--doc-db",
        default="artifacts/db_full/candidates.parquet",
        help="DB used to define doc-poor structures for c2h",
    )
    ap.add_argument(
        "--test-like-spectra",
        action="store_true",
        help="random subset of each query's spectra, count drawn from the stand-in test's "
        "spectra-per-molecule distribution (seeded by qid)",
    )
    ap.add_argument(
        "--interleave", action="store_true", help="alternate queries of the splits (interim use)"
    )
    args = ap.parse_args()

    t0 = time.time()
    rows = splits.load_rows(args.train, args.ik14)
    sd = Path(args.split_dir)
    assign = pd.read_parquet(sd / "row_assign.parquet")
    struct = pd.read_parquet(sd / "structures.parquet")
    info = json.loads((sd / "info.json").read_text())
    queries = [q for q in build_queries(rows, assign, struct) if q.split in args.splits]
    if args.max_queries_per_split:
        keep = []
        for split in args.splits:
            qs = [q for q in queries if q.split == split]
            step = max(1, len(qs) // args.max_queries_per_split)
            keep += qs[::step][: args.max_queries_per_split]
        queries = keep
    if args.interleave:  # alternate the splits: interim results cover every split early
        by = [[q for q in queries if q.split == sp] for sp in args.splits]
        queries = [q for grp in zip_longest(*by) for q in grp if q is not None]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        queries = queries[si::sn]
        print(f"shard {si}/{sn}: {len(queries)} queries", flush=True)
        args.tag += f"_s{si}of{sn}"
    if args.test_like_spectra:  # cut each query to a test-like number of spectra (27 Nov)
        sizes = np.repeat(np.arange(1, 10), TEST_SPECTRA_COUNTS)
        for q in queries:
            rng = np.random.default_rng(int(hashlib.sha1(q.qid.encode()).hexdigest()[:8], 16))
            k = int(rng.choice(sizes))
            if len(q.rows) > k:
                keep_i = np.sort(rng.choice(len(q.rows), size=k, replace=False))
                q.rows, q.precursor_mz = q.rows[keep_i], q.precursor_mz[keep_i]
                q.adducts = [q.adducts[i] for i in keep_i]
        n = np.array([len(q.rows) for q in queries])
        print(f"test-like spectra: per-query counts now {np.bincount(n)[1:].tolist()} (1, 2, ...)",
              flush=True)  # fmt: skip
    doc = doc_flags(sd, args.doc_db)
    for q in queries:
        q.doc_poor = bool(doc.get(q.ik14, False))
    print(f"{len(queries)} queries; loaded in {time.time() - t0:.0f}s", flush=True)

    kw = json.loads(args.cfg) if args.cfg else {}
    predictor = PREDICTORS[args.predictor](**kw)
    res = evaluate(
        predictor,
        queries,
        rows,
        assign,
        args.conditions,
        args.workers,
        max_rank=args.max_rank,
    )
    if hasattr(predictor, "write_dump"):
        predictor.write_dump()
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
        "workers": args.workers,
        "ranks": res.get("_ranks", {}),
        "flags": res.get("_flags", {}),  # per query: in the scored subset (c1/c1s/c1x/c2h)
    }
    payload["cfg"] = kw
    (out / f"{args.predictor}{args.tag}.json").write_text(
        json.dumps(payload, indent=2, default=float)
    )


if __name__ == "__main__":
    main()

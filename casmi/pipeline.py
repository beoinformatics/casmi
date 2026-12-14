"""End-to-end inference: test.parquet -> submission.csv.

    python -m casmi.pipeline --test data/raw/test.parquet --artifacts artifacts --out submission.csv

Artifacts layout (what scripts/package_kaggle.py bundles):
    <artifacts>/library/{peaks.npz, meta.parquet, structures.parquet, config.json}
    <artifacts>/db/candidates.parquet            (or db_full/, selected by cfg "db")
    <artifacts>/db/fp_morgan2_2048.npy          (learned ranker; aligned with db/candidates;
                                                  or fp_morgan2_2048_zst/, the chunked store)
    <artifacts>/models/<name>/{model.pt, config.json}

``cfg`` is a dict: ``{"ranker": "baseline" | "learned" | "fusion", "model": "models/gpu1",
"prior_weight": 0.2, "fusion": "models/fusion", "analog": "analog", ...}``; the remaining keys
configure BaselineConfig (ppm, hit_threshold, ...).

The library is every train spectrum except bad labels (physical |ppm| > 100 for its labelled
structure). Spectra are preprocessed with the config stored in library/config.json, so test and
library preprocessing always match.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import chem, io
from casmi.candidates.baseline import BaselineConfig, BaselineRanker
from casmi.candidates.db import CandidateDB
from casmi.candidates.library import SpectralLibrary, load_structures

FALLBACK_PPM = (10.0, 30.0, 100.0)
PROGRESS_EVERY = 20
# time guard (10 Dec): when the projected end of the ranking loop passes TIME_SAFE_S after the
# start of run(), the expensive rescorers are switched off for the remaining molecules (Dcut-family
# ranking only), so a slow hidden test still yields a full submission inside Kaggle's 9 h
TIME_SAFE_S = 8.5 * 3600  # 7.5 h until 11 Dec (fired at molecule 6 on 038e/g/h, see the loop)
GUARD_WARMUP = 5  # molecules excluded from the rate (cold start)
GUARD_FIRST = 20  # first guard check after this many molecules
GUARDED_WEIGHTS = ("physics_weight", "physics2_weight", "sheet_weight", "org_plant_weight",
                   "org_other_weight", "vote_weight", "xpol_weight")  # fmt: skip


def time_guard(base_cfg, elapsed_s: float, rate_s: float, left: int, safe_s: float = TIME_SAFE_S):
    """A cheaper copy of ``base_cfg`` (rescorer weights 0) if elapsed + left * rate passes safe_s,
    else None."""
    if elapsed_s + rate_s * left <= safe_s:
        return None
    off = {f: 0.0 for f in GUARDED_WEIGHTS if hasattr(base_cfg, f) and getattr(base_cfg, f)}
    return replace(base_cfg, **off) if off else None
# never crash on one molecule: slots still empty after the window passes are filled with the
# nearest-mass structures of the full DB (any distance); a list that is still empty gets caffeine
LAST_RESORT = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"  # caffeine
M_PROTON_ = 1.007276


def fallback_mass(precursor_mz, adducts) -> float:
    """Neutral mass of a query; if the adducts do not parse, precursor m/z -/+ a proton."""
    from casmi.candidates.baseline import query_mass

    try:
        m = query_mass(precursor_mz, adducts)
        if np.isfinite(m) and m > 0:
            return float(m)
    except Exception:
        pass
    mz = float(np.nanmedian(np.asarray(precursor_mz, float)))
    neg = sum(str(a).endswith("-") for a in adducts) > len(adducts) / 2
    return mz + M_PROTON_ if neg else mz - M_PROTON_


def fill_nearest(db, mass: float, out: list, seen: set, n_want: int, width: int = 64) -> int:
    """Append the full DB's structures nearest in mass (any distance; the db_keep restriction is
    lifted) until ``out`` has ``n_want`` entries. Returns the number added."""
    if not np.isfinite(mass) or len(out) >= n_want:
        return 0
    keep, db.keep = db.keep, None
    try:
        i, n0 = int(np.searchsorted(db.mass, mass)), len(out)
        while True:
            lo, hi = max(0, i - width), min(len(db), i + width)
            win = db.rows(lo, hi)
            order = np.argsort(np.abs(win.mass.to_numpy(float) - mass), kind="stable")
            for smi in win.smiles.to_numpy()[order]:
                k = chem.inchikey14(smi) or smi
                if k not in seen:
                    seen.add(k)
                    out.append(smi)
                    if len(out) >= n_want:
                        return len(out) - n0
            if lo == 0 and hi == len(db):
                return len(out) - n0
            width *= 4
    finally:
        db.keep = keep


def mem_gb() -> str:
    """Current and peak resident memory of this process (Linux), e.g. '3.1/3.4 GB'."""
    try:
        txt = Path("/proc/self/status").read_text()
        rss = hwm = 0
        for line in txt.splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1])
        return f"{rss / 1e6:.1f}/{hwm / 1e6:.1f} GB"
    except OSError:
        return "?"


def library_junk(meta: pd.DataFrame, junk_ppm: float = 100.0) -> np.ndarray:
    """Physical ppm of each library spectrum against its labelled structure. Unparsable
    adducts are kept."""
    junk = np.zeros(len(meta), bool)
    for add, idx in meta.groupby("adduct").indices.items():
        try:
            a = chem.parse_adduct(add)
        except ValueError:
            continue
        theo = a.n_mol * meta.mass.to_numpy()[idx] + a.delta - a.charge * chem.ELECTRON_MASS
        theo /= abs(a.charge)
        ppm = (meta.precursor_mz.to_numpy()[idx] - theo) / theo * 1e6
        junk[idx] = np.abs(ppm) > junk_ppm
    return junk


class InputDataError(ValueError):
    """The test file does not look like what the pipeline was validated on (strict mode)."""


REQUIRED_COLS = (
    "molecule_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_ev",
)
MAX_CE_UNKNOWN = 0.05  # share of spectra without a usable collision energy
MAX_SHORT_LISTS = 0.02  # share of molecules with fewer than 25 guesses after window widening


def validate_test(test: pd.DataFrame) -> dict:
    """Strict input checks (2026-11-18: during debugging, fail loudly instead of degrading).
    Raises InputDataError listing every problem; returns summary counts otherwise."""
    from casmi.models.featurize import instrument_family

    problems = []
    missing = [c for c in REQUIRED_COLS if c not in test.columns]
    if missing:
        raise InputDataError(f"test file lacks columns {missing}")
    adducts = test.adduct.astype(str)
    bad_add = sorted(set(adducts) - set(chem.TEST_ADDUCTS))
    if bad_add:
        problems.append(f"adducts outside the 10 test adducts: {bad_add}")
    sign = {}
    for a in set(adducts) - set(bad_add):
        try:
            sign[a] = "positive" if chem.parse_adduct(a).charge > 0 else "negative"
        except ValueError:
            problems.append(f"adduct {a!r} does not parse")
    mode = test.ionization_mode.astype(str)
    if not mode.isin(["positive", "negative"]).all():
        problems.append(f"ionization modes {sorted(set(mode) - {'positive', 'negative'})}")
    mismatch = adducts.map(sign).notna() & (adducts.map(sign) != mode)
    if mismatch.any():
        problems.append(f"{int(mismatch.sum())} spectra whose adduct polarity != ionization_mode")
    fam = test.instrument_type.map(instrument_family)
    if (fam != "timstof").any():
        vc = test.instrument_type[fam != "timstof"].astype(str).value_counts().head(5).to_dict()
        problems.append(f"{int((fam != 'timstof').sum())} spectra not recognised as timsTOF: {vc}")

    def ce_ok(v) -> bool:
        try:
            a = np.asarray(v, float).ravel()
        except (TypeError, ValueError):
            return False
        return bool(a.size and np.isfinite(a).any())

    ce_unknown = 1.0 - float(test.collision_energy_ev.map(ce_ok).mean())
    if ce_unknown > MAX_CE_UNKNOWN:
        ex = test.collision_energy_ev.head(3).tolist()
        problems.append(f"collision energy unusable for {ce_unknown:.1%} of spectra (e.g. {ex})")
    pmz = pd.to_numeric(test.precursor_mz, errors="coerce")
    if not (np.isfinite(pmz) & (pmz > 50)).all():
        problems.append(f"{int((~(np.isfinite(pmz) & (pmz > 50))).sum())} bad precursor m/z")
    n_mz = test.ms2_mzs.map(lambda v: 0 if v is None else len(v))
    n_it = test.ms2_normalized_intensities.map(lambda v: 0 if v is None else len(v))
    if (n_mz == 0).any() or (n_mz != n_it).any():
        problems.append(
            f"{int((n_mz == 0).sum())} spectra without peaks, {int((n_mz != n_it).sum())} with"
            " m/z / intensity length mismatch"
        )
    if problems:
        raise InputDataError("strict input check failed:\n  " + "\n  ".join(problems))
    return {
        "n_spectra": len(test),
        "n_molecules": int(test.molecule_id.nunique()),
        "ce_unknown": ce_unknown,
        "adducts": adducts.value_counts().to_dict(),
    }


def _profile_kw(art: Path, phys: dict) -> dict:
    """Optional learned H-shift profiles in the physics scorer (cfg "physics_profile": artifacts
    path of a casmi.models.peakprofile checkpoint; "physics_profile_mix": its share, default 1)."""
    kw = {}
    if phys.get("physics_profile"):
        kw["profile"] = str(art / phys["physics_profile"])
        kw["profile_mix"] = float(phys.get("physics_profile_mix", 1.0))
    if phys.get("physics_fragcorr"):  # per-fragment bond-weight correction (casmi.fragcorr)
        kw["fragcorr"] = str(art / phys["physics_fragcorr"])
        kw["fragcorr_variant"] = phys.get("physics_fragcorr_variant", "any")
        kw["fragcorr_beta"] = float(phys.get("physics_fragcorr_beta", 1.0))
    return kw


def attach_rescorers(learned, art: Path, phys: dict) -> None:
    """Top-k rescore terms of a LearnedRanker: Learned Physics or the Simple Physics scorer
    (``physics_weight``), and the formula-word model (``physics2_weight``). Shared by the Kaggle
    pipeline and scripts/evaluate.py so validation runs score exactly what is submitted."""
    lcfg = learned.cfg
    if lcfg.physics_weight > 0 and phys.get("learned_physics"):
        # Learned Physics (casmi.learned_physics; cfg "learned_physics": checkpoint under
        # artifacts/): log-likelihood under the curve + comb network's synthetic spectra
        from casmi.learned_physics import LearnedPhysicsScorer

        learned.physics = LearnedPhysicsScorer(
            str(art / phys["learned_physics"]),
            str(art / phys.get("barriers", "cleave/bond_barriers")),
            str(art / phys["bond_table"]) if phys.get("bond_table") else "",
            variants=str(art / phys["variants"]) if phys.get("variants") else "",
            max_heavy=int(phys.get("lp_max_heavy", 60)),
            adduct_model=str(art / phys["learned_physics_adduct"])
            if phys.get("learned_physics_adduct")
            else "",
        )
        if phys.get("learned_physics_adduct"):
            print(f"Learned Physics hybrid: {phys['learned_physics_adduct']} for Na+/K+/Cl- "
                  "spectra", flush=True)  # fmt: skip
        print(
            f"physics rescore: Learned Physics {phys['learned_physics']}, "
            f"weight {lcfg.physics_weight}, top {lcfg.physics_top}, "
            f"max heavy atoms {learned.physics.max_heavy}",
            flush=True,
        )
    elif lcfg.physics_weight > 0:  # physics rescore of the model's top candidates
        from casmi.physics import PhysicsScorer

        learned.physics = PhysicsScorer(
            str(art / phys.get("barriers", "cleave/bond_barriers")),
            str(art / phys["bond_table"]) if phys.get("bond_table") else "",
            variants=str(art / phys["variants"]) if phys.get("variants") else "",
            **_profile_kw(art, phys),
        )
        print(f"physics rescore: {phys}, weight {lcfg.physics_weight}, top {lcfg.physics_top}")
    if phys.get("trust_ranker"):  # learned library-trust ranker (casmi/candidates/trust.py)
        from casmi.candidates.trust import TrustRanker

        learned.trust = TrustRanker(str(art / phys["trust_ranker"]))
        print(f"trust ranker: {phys['trust_ranker']} (window order; library hits stay in the "
              "window)", flush=True)  # fmt: skip
    if phys.get("analog_ranker"):  # learned analog ranker (casmi/candidates/analog_rank.py)
        from casmi.candidates.analog_rank import AnalogRanker

        learned.arank = AnalogRanker(str(art / phys["analog_ranker"]))
        print(f"analog ranker: {phys['analog_ranker']} (window order; hits rule per cfg arank_hits)"
              , flush=True)  # fmt: skip
    if lcfg.physics2_weight > 0 and phys.get("formula_word"):
        # formula-word model (casmi.formula_word_scorer) as a second rescore term on the same
        # top candidates; with physics_weight 0 it is the only rescore ("FW alone")
        from casmi.formula_word_scorer import FormulaWordScorer

        learned.physics2 = FormulaWordScorer(str(art / phys["formula_word"]))
        print(
            f"second rescore: formula-word {phys['formula_word']}, weight "
            f"{lcfg.physics2_weight}, top {lcfg.physics_top}",
            flush=True,
        )
    if (lcfg.org_plant_weight > 0 or lcfg.org_other_weight > 0) and phys.get("organism_flags"):
        # source-organism prior (scripts/build_organism_flags.py): std IK14 -> "plant" / "other"
        import pandas as _pd

        fp = art / phys["organism_flags"]
        if not fp.exists():
            import glob

            hits = sorted(glob.glob(f"/kaggle/input/**/{fp.name}", recursive=True))
            fp = Path(hits[0]) if hits else fp
        of = _pd.read_parquet(fp)
        learned.organism = dict(zip(of.ik14_std, np.where(of.has_plant, "plant", "other")))
        print(f"organism prior: {fp}, {len(learned.organism):,} structures, plant weight "
              f"{lcfg.org_plant_weight}, other {lcfg.org_other_weight}", flush=True)
    if lcfg.sheet_weight > 0 and phys.get("sheet_model"):
        # SheetNet (casmi.models.sheet_scorer): the top candidates scored as one group by the
        # answer-sheet log-likelihood ratio; sheets table under artifacts/<sheets>
        from casmi.models.sheet_scorer import SheetScorer

        sm = art / phys["sheet_model"]
        if not sm.exists():  # extra Kaggle datasets mount at varying depths: search by the last two parts
            import glob

            hits = glob.glob(f"/kaggle/input/**/{sm.parent.name}/{sm.name}", recursive=True)
            print(f"sheet model {sm} not found; search -> {hits[:3]}", flush=True)
            if hits:
                sm = Path(hits[0])
        learned.sheet = SheetScorer(str(sm),
                                    str(art / phys.get("sheets", "sheets")),
                                    barriers=str(art / phys.get("barriers", "models/physics_v1/bond_barriers")))  # fmt: skip
        print(f"sheet rescore: {phys['sheet_model']}, weight {lcfg.sheet_weight}, top "
              f"{lcfg.physics_top}, sheets {len(learned.sheet.store):,}", flush=True)  # fmt: skip


def build_ranker(art: Path, lib, db, st, cfg: dict, db_dir: str = "db"):
    """cfg keys ranker/model/prior_weight/fusion pick the ranker; the rest is BaselineConfig.
    ``db_dir``: the artifacts subdirectory holding candidates.parquet and its fingerprints."""
    cfg = dict(cfg)
    kind = cfg.pop("ranker", "baseline")
    model, prior_weight = cfg.pop("model", "models/gpu1"), cfg.pop("prior_weight", 0.2)
    model2 = cfg.pop("model2", "")  # learned: second scoring model, equal-weight z-sum
    ensemble = cfg.pop("model_ensemble", [])  # learned: extra first-stage models, z-mean
    fusion = cfg.pop("fusion", "models/fusion")
    analog = cfg.pop("analog", "")  # AnalogIndex dir under artifacts/ (fusion an_* features)
    fusion_prior = cfg.pop("fusion_prior", 0.0)  # documentation prior added to the fusion score
    analog_exact = cfg.pop("analog_exact", 0)  # modified-cosine re-scored analog rows
    generate = cfg.pop("generate", False)  # analog-derived candidates
    analog_vote = cfg.pop("analog_vote", "")  # learned: AnalogIndex dir for cfg vote_weight
    fwd_model = cfg.pop("fwd_model", "")
    proton_model = cfg.pop("proton_model", "")
    cleave_model = cfg.pop("cleave_model", "")  # with proton_model: factorised forward (ffm_*)
    fwd_weight, frag_weight = cfg.pop("fwd_weight", 0.0), cfg.pop("frag_weight", 0.0)
    rerank_top_k = cfg.pop("rerank_top_k", 30)
    model_rerank_top = cfg.pop("model_rerank_top", None)  # 7 Dec: main-window graph-rerank depth
    rerank_max_heavy = cfg.pop("rerank_max_heavy", 0)
    rerank_adducts = tuple(cfg.pop("rerank_adducts", ()))
    # documentation-prior weights and the per-spectrum aggregation rule (LearnedConfig fields)
    lkeys = (
        "w_coconut",
        "w_pmid",
        "w_spectral",
        "w_np",
        "w_sid",
        "w_syn",
        "agg",
        "diversity",
        "physics_weight",
        "physics_top",
        "physics2_weight",
        "sheet_weight",
        "org_plant_weight",
        "org_other_weight",
        "vote_weight",
        "gen_max_total",
        "gen_block_start",
        "gen_block_n",
        "pmid_weight",
        "lib_sim",
        "lib_agg",
        "xpol_weight",
        "xpol_center",
        "xpol_scale",
        "channels",
        "alternate",
        "lib_shift",
        "arank_hits",
    )
    lextra = {k: cfg.pop(k) for k in lkeys if k in cfg}
    if kind == "learned" and generate:  # analog-derived candidates in the learned window
        lextra["generate"] = True
    # two-tier candidates (casmi.candidates.tiered): cfg "tier2_db" = artifacts subdirectory of
    # the big tier (e.g. "db_full"), ranked by the contrastive model + prior and given the ranks
    # "tier2_slots" unless the best library cosine reaches "tier2_gate"
    tier2_db = cfg.pop("tier2_db", "")
    tier2_slots = tuple(cfg.pop("tier2_slots", (2, 4, 6)))
    tier2_gate = cfg.pop("tier2_gate", 0.9)
    # tier-2 scoring/promotion (4 Dec): popularity weight, graph-rerank depth of the tier-2 window
    # (peakatom models; the main model's own depth is 1024), promotion threshold (0 = off)
    tier2_opts = {
        "pop_weight": cfg.pop("tier2_pop", 0.0),
        "rerank_top": cfg.pop("tier2_rerank_top", 64),
        "promote_s": cfg.pop("tier2_promote_s", 0.0),
        "promote_pop": cfg.pop("tier2_promote_pop", 5.0),
        # margin rules (6 Dec; TierConfig.rel_promote / rel_aggressive / slots_aggressive)
        "rel_promote": cfg.pop("tier2_rel_promote", None),
        "rel_aggressive": cfg.pop("tier2_rel_aggressive", None),
        "slots_aggressive": tuple(cfg.pop("tier2_slots_aggressive", (2, 4, 6, 8, 10))),
        # rank-2 rule (7 Dec; TierConfig.rank2_weak / rank2_t2z)
        "rank2_weak": cfg.pop("tier2_rank2_weak", None),
        "rank2_t2z": float(cfg.pop("tier2_rank2_t2z", 0.0)),
    }
    # physics-only ranker (casmi.candidates.physrank): counted bond table / fitted barriers under
    # artifacts/, optional proton_model for charge retention, competing-channel survival gamma
    phys = {
        k: cfg.pop(k)
        for k in (
            "barriers",
            "bond_table",
            "gamma",
            "prescreen",
            "rescore",
            "variants",
            "physics_profile",
            "physics_profile_mix",
            "physics_fragcorr",
            "physics_fragcorr_variant",
            "physics_fragcorr_beta",
            "learned_physics",
            "learned_physics_adduct",
            "formula_word",
            "lp_max_heavy",
            "trust_ranker",
            "analog_ranker",
            "sheet_model",
            "sheets",
            "organism_flags",
        )
        if k in cfg
    }
    bcfg = BaselineConfig(**cfg)
    base = BaselineRanker(lib, db, st, bcfg)
    if kind == "baseline":
        return base
    if kind == "physics":
        from casmi.candidates.physrank import PhysicsConfig, PhysicsRanker
        from casmi.physics import PhysicsScorer

        scorer = PhysicsScorer(
            str(art / phys.get("barriers", "cleave/bond_barriers")),
            str(art / phys["bond_table"]) if phys.get("bond_table") else "",
            proton=str(art / proton_model) if proton_model else "",
            gamma=phys.get("gamma"),
            variants=str(art / phys["variants"]) if phys.get("variants") else "",
            **_profile_kw(art, phys),
        )
        pc = PhysicsConfig(
            prescreen=phys.get("prescreen", PhysicsConfig.prescreen),
            rescore=phys.get("rescore", PhysicsConfig.rescore),
        )
        print(f"physics ranker: {phys}, proton {proton_model or 'off'}, {pc}", flush=True)
        return PhysicsRanker(base, scorer, pc)
    if kind not in ("learned", "fusion"):
        raise ValueError(f"unknown ranker {kind!r}")
    from casmi.candidates.fpstore import fp_path, load_fp
    from casmi.candidates.learned import LearnedConfig, LearnedRanker, load_model

    fp = load_fp(fp_path(art / db_dir))
    if len(fp) != len(db):
        raise ValueError(f"fingerprints ({len(fp):,}) don't match the DB ({len(db):,})")
    net, mcfg = load_model(str(art / model))
    mrt = model_rerank_top
    if mrt is not None and hasattr(net, "cross_rerank") and hasattr(net, "cfg"):
        net.cfg = replace(net.cfg, rerank_top=int(mrt))
        print(f"main model rerank_top {int(mrt)}", flush=True)
    lcfg = LearnedConfig(
        ppm=bcfg.ppm,
        tol=bcfg.tol,
        hit_threshold=bcfg.hit_threshold,
        prior_weight=prior_weight,
        fwd_weight=fwd_weight,
        frag_weight=frag_weight,
        rerank_top_k=rerank_top_k,
        rerank_max_heavy=rerank_max_heavy,
        rerank_adducts=rerank_adducts,
        **lextra,
    )
    print(f"learned ranker: {model} ({mcfg.get('n_params', '?')} params), {lcfg}", flush=True)
    fwd = frag = None
    if fwd_weight > 0 and fwd_model:
        from casmi.models.cleavage import ForwardScorer

        fwd = ForwardScorer(str(art / fwd_model))
        print(f"forward model: {fwd_model}", flush=True)
    # cfg "proton_model": casmi.models.proton model dir; weights the fragment explainer's depth-1
    # assignments by P(this half keeps the charge) and adds the frag_charge feature
    proton = None
    if proton_model:
        from casmi.models.proton import ProtonScorer

        proton = ProtonScorer(str(art / proton_model))
        print(f"proton model: {proton_model}", flush=True)
    ffm = None
    if proton is not None and cleave_model:
        from casmi.models.ffm import FactorisedForward
        from casmi.models.proton import CleavageProbScorer

        ffm = FactorisedForward(proton, CleavageProbScorer(str(art / cleave_model)))
        print(f"factorised forward model: {proton_model} x {cleave_model}", flush=True)
    if frag_weight > 0:
        from casmi.fragment import FragmentScorer

        # small cache: the default 50k tables (0.1-4 MB each) grew by ~100 MB per molecule and
        # killed the Kaggle kernel at ~270 molecules (009 v16); structures recur only within a
        # molecule (learned reranker + fusion), so a few hundred entries are enough
        frag = FragmentScorer(cache_size=256, proton=proton)
    learned = LearnedRanker(base, fp, net, lcfg, fwd=fwd, frag=frag)
    if model2:
        net2, mcfg2 = load_model(str(art / model2))
        core1, core2 = getattr(net, "base", net), getattr(net2, "base", net2)
        p1 = getattr(core1.cfg, "per_spectrum_peaks", None) or getattr(core1.cfg, "n_peaks", None)
        p2 = getattr(core2.cfg, "per_spectrum_peaks", None) or getattr(core2.cfg, "n_peaks", None)
        if p1 != p2:
            raise ValueError(f"model2 peak budget {p2} != model {p1}")
        learned.second = net2
        print(f"second model: {model2} ({mcfg2.get('n_params', '?')} params)", flush=True)
    for path in ensemble:
        net_e, mcfg_e = load_model(str(art / path))
        learned.ensemble.append(net_e)
        print(f"ensemble model: {path} ({mcfg_e.get('n_params', '?')} params)", flush=True)
    if ensemble:
        print(f"first-stage ensemble: {1 + len(ensemble)} models (z-mean)", flush=True)
    attach_rescorers(learned, art, phys)
    if analog_vote:
        from casmi.candidates.analog import AnalogConfig, AnalogIndex

        found = [art / analog_vote, *Path("/kaggle/input").glob(f"**/{analog_vote}")]
        adir = next((d for d in found if (d / "rows.parquet").exists()), art / analog_vote)
        learned.analog = AnalogIndex(str(adir), AnalogConfig(exact_top_rows=analog_exact or 300))
        if learned.analog.n_lib_rows != len(lib.meta):
            raise ValueError(
                f"analog index {adir} covers {learned.analog.n_lib_rows:,} library rows, the"
                f" library has {len(lib.meta):,} (cfg library_extra must match the index build)"
            )
        ex = learned.analog.cfg.exact_top_rows
        print(f"analog vote: {adir} ({len(learned.analog.rows):,} spectra), weight "
              f"{lcfg.vote_weight}, exact {ex}", flush=True)  # fmt: skip
        if lcfg.generate:
            print(f"analog generation: on (max {lcfg.gen_max_total} per query, block from rank "
                  f"{lcfg.gen_block_start or 'mixed'})", flush=True)  # fmt: skip
    if kind == "learned":
        if tier2_db:
            learned = with_tier2(
                learned, art, lib, st, bcfg, lcfg, net, tier2_db, tier2_slots, tier2_gate,
                **tier2_opts,
            )  # fmt: skip
        return learned
    from casmi.fusion import FusionConfig, FusionFeaturizer, FusionRanker

    fcfg = FusionConfig(
        ppm=bcfg.ppm,
        tol=bcfg.tol,
        hit_threshold=bcfg.hit_threshold,
        prior_weight=fusion_prior,
        analog_exact_rows=analog_exact,
        generate=generate,
        diversity=lextra.get("diversity", 0.0),
    )
    aidx = None
    if analog:
        from casmi.candidates.analog import AnalogIndex

        aidx = AnalogIndex(str(art / analog))
        if aidx.n_lib_rows != len(lib.meta):
            raise ValueError(
                f"analog index {analog} covers {aidx.n_lib_rows:,} library rows, the library has"
                f" {len(lib.meta):,} (cfg library_extra must match the index build)"
            )
        print(f"analog index: {analog} ({len(aidx.rows):,} spectra)", flush=True)
    # the featurizer does the fusion path's fragment scoring: share the small-cache scorer (its
    # own default FragmentScorer() kept 50k tables -> the v18 memory growth)
    if frag is None:
        from casmi.fragment import FragmentScorer

        frag = FragmentScorer(cache_size=256, proton=proton)
    fz = FusionFeaturizer(learned, fcfg, fragment=frag, analog=aidx, ffm=ffm)
    ranker = FusionRanker.load(fz, str(art / fusion))
    print(f"fusion ranker: {fusion}, {len(ranker.features)} features, {fcfg}", flush=True)
    if tier2_db:
        ranker = with_tier2(
            ranker, art, lib, st, bcfg, lcfg, net, tier2_db, tier2_slots, tier2_gate,
            **tier2_opts,
        )  # fmt: skip
    return ranker


def perturb_test(test: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Input controls (see run(): cfg "perturb")."""
    test = test.copy()
    if kind == "no_ce":
        test["collision_energy_ev"] = [[] for _ in range(len(test))]
    elif kind == "one_spectrum":
        test = test.groupby("molecule_id", sort=False).head(1)
    elif kind == "scramble":
        rng = np.random.default_rng(0)
        mid = test.molecule_id.to_numpy()
        perm = rng.permutation(len(test))
        for _ in range(20):  # re-draw the fixed points (a spectrum kept by its own molecule)
            same = np.flatnonzero(mid[perm] == mid)
            if not len(same):
                break
            perm[same] = perm[rng.permutation(same)]
        kept = float((mid[perm] == mid).mean())
        for c in ("ms2_mzs", "ms2_normalized_intensities"):
            test[c] = test[c].to_numpy()[perm]
        print(f"PERTURB scramble: peak lists permuted across spectra ({kept:.3f} own)", flush=True)
    else:
        raise ValueError(f"unknown perturb {kind!r}")
    n_mol = test.molecule_id.nunique()
    print(f"PERTURB {kind}: {len(test)} spectra, {n_mol} molecules", flush=True)
    return test


def with_tier2(
    main, art: Path, lib, st, bcfg, lcfg, net, tier2_db, slots, gate,
    pop_weight=0.0, rerank_top=64, promote_s=0.0, promote_pop=5.0,
    rel_promote=None, rel_aggressive=None, slots_aggressive=(2, 4, 6, 8, 10),
    rank2_weak=None, rank2_t2z=0.0,
):  # fmt: skip
    """Wrap ``main`` in a TieredRanker whose big tier is the main model + prior (no
    forward/fragment/physics rescorers: tier 2 only fills a few gated slots) on
    ``artifacts/<tier2_db>``. A peakatom model graph-reranks only the ``rerank_top`` best rows of
    the (large) tier-2 window; ``pop_weight`` adds the popularity term (LearnedConfig.pop_weight);
    ``promote_s`` > 0 lets a confident, documented tier-2 leader take rank 1 (TierConfig)."""
    import copy

    from casmi.candidates.fpstore import fp_path, load_fp
    from casmi.candidates.learned import LearnedRanker
    from casmi.candidates.tiered import TierConfig, TieredRanker

    meta_cols = ["n_sid"]  # 90M rows: only what the popularity term reads
    db2 = CandidateDB(str(art / tier2_db / "candidates.parquet"), meta_cols=meta_cols)
    fp2 = load_fp(fp_path(art / tier2_db))
    if len(fp2) != len(db2):
        raise ValueError(f"tier 2: {len(fp2):,} fingerprints vs {len(db2):,} DB rows")
    base2 = BaselineRanker(lib, db2, st, bcfg)
    net2 = net
    if hasattr(net, "cross_rerank") and hasattr(net, "cfg"):  # peakatom: own rerank depth
        net2 = copy.copy(net)  # shares the weights; cfg and the query cache are its own
        net2.cfg = replace(net.cfg, rerank_top=int(rerank_top))
    lcfg2 = replace(
        lcfg, fwd_weight=0.0, frag_weight=0.0, physics_weight=0.0, physics2_weight=0.0,
        pop_weight=float(pop_weight),
    )  # fmt: skip
    t2 = LearnedRanker(base2, fp2, net2, lcfg2)
    tcfg = TierConfig(
        slots=tuple(slots), gate_cos=gate, promote_s=float(promote_s),
        promote_pop=float(promote_pop), rel_promote=rel_promote, rel_aggressive=rel_aggressive,
        slots_aggressive=tuple(slots_aggressive),
        rank2_weak=rank2_weak, rank2_t2z=float(rank2_t2z),
    )  # fmt: skip
    print(f"tier 2: {tier2_db} ({len(db2):,} structures), {tcfg}", flush=True)
    return TieredRanker(main, t2, tcfg)


def _ice_wheels_for_python(pkg: str) -> str:
    """The ICEBERG package bundles an RDKit 2025.03 wheel for one CPython (cp312); the Kaggle
    image moved to 3.13 (026o, 25 Nov: pip install failed). If its wheel doesn't fit this
    interpreter, copy the package to /tmp/ice_pkg with a matching wheel from an attached dataset
    (casmi26-icewheels)."""
    import glob
    import shutil
    import sys

    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    own = glob.glob(os.path.join(pkg, "wheels", "rdkit-*"))
    if not own or any(f"-{tag}-" in os.path.basename(w) for w in own):
        return pkg
    alt = [w for w in glob.glob("/kaggle/input/**/rdkit-2025.*.whl*", recursive=True)
           if f"-{tag}-" in os.path.basename(w) and "x86_64" in w]  # fmt: skip
    if not alt:
        print(f"ICEBERG: no RDKit 2025 wheel for {tag} attached; bundled {own}", flush=True)
        return pkg
    dst = "/tmp/ice_pkg"
    if not os.path.isdir(dst):
        shutil.copytree(pkg, dst, ignore=shutil.ignore_patterns("rdkit-*", "__pycache__"))
        name = os.path.basename(alt[0])
        name = name if name.endswith(".ice") else name + ".ice"
        shutil.copy(alt[0], os.path.join(dst, "wheels", name))
    print(f"ICEBERG: package copied to {dst} with {os.path.basename(alt[0])} for {tag}", flush=True)
    return dst


def iceberg_rerank(rows, ice_lists, test, ice_cfg: dict, elapsed_s: float):
    """ICEBERG re-sort of same-formula groups (see cfg "iceberg" in run); returns new rows."""
    import glob
    import sys

    t0 = time.time()
    try:
        hits = sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True), key=len)
        pkg = ice_cfg.get("pkg") or (os.path.dirname(hits[0]) if hits else "")
        if not pkg:
            print("ICEBERG: package not found, order kept", flush=True)
            return rows
        pkg = _ice_wheels_for_python(pkg)
        sys.path.insert(0, pkg)
        from fuse import build_ice_input, ice_candidates, rerank, run_ice

        top_n, lam = int(ice_cfg.get("top_n", 40)), float(ice_cfg.get("lam", 1.0))
        # leave 45 min of the 9 h limit for writing and slack
        budget = min(float(ice_cfg.get("budget_s", 10800)), 9 * 3600 - elapsed_s - 2700)
        cands = {m: ice_candidates(s, f, top_n) for m, (s, _, f) in ice_lists.items()}
        cands = {m: c for m, c in cands.items() if c}
        items = build_ice_input(test, cands)
        n_sp = sum(len(it["spectra"]) for it in items)
        print(f"ICEBERG: {len(items)} molecules, {sum(len(c) for c in cands.values())} "
              f"candidates, {n_sp} covered spectra, budget {budget:.0f}s, package {pkg}",
              flush=True)  # fmt: skip
        if budget < 600:
            print("ICEBERG: no time left, order kept", flush=True)
            return rows
        ice = run_ice(pkg, items, workdir="/tmp/ice_work", device=ice_cfg.get("device", "cuda"),
                      budget_s=budget, site="/tmp/ice_site")  # fmt: skip
        new, n_moved = [], 0
        for mid, smi in rows:
            if mid in ice_lists and ice.get(str(mid)):
                s, sc, f = ice_lists[mid]
                order = rerank(s, None, sc, f, ice[str(mid)], lam=lam, top_n=top_n)
                n_moved += order != list(range(len(s)))
                smi = ";".join(s[i] for i in order)
            new.append((mid, smi))
        print(f"ICEBERG: {len(ice)} molecules scored, {n_moved} lists re-ordered, lam {lam}, "
              f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
        return new
    except Exception as e:  # the probe must never cost the submission
        print(f"ICEBERG failed ({type(e).__name__}: {e}), order kept", flush=True)
        return rows


def _formula(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else f"_bad:{smi}"


def glacier_rerank(rows, test, gl_cfg: dict, elapsed_s: float, extra: dict | None = None):
    """GLACIER re-sort of same-formula groups in each final list (see cfg "glacier" in run).
    rows: [(molecule_id, 'smi;smi;...')] in final order; extra: mid -> further window candidates
    appended below the list before the re-sort (top_n deep, as theirs); returns 25-long rows."""
    import glob
    import sys

    t0 = time.time()
    try:
        ice_hits = sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True), key=len)
        gl_hits = sorted(glob.glob("/kaggle/input/**/gl_runner.py", recursive=True), key=len)
        ice_pkg = gl_cfg.get("ice_pkg") or (os.path.dirname(ice_hits[0]) if ice_hits else "")
        gl_pkg = gl_cfg.get("pkg") or (os.path.dirname(gl_hits[0]) if gl_hits else "")
        if not ice_pkg or not gl_pkg:
            print(f"GLACIER: package missing (ice {ice_pkg!r}, gl {gl_pkg!r}), order kept",
                  flush=True)  # fmt: skip
            return rows
        ice_pkg = _ice_wheels_for_python(ice_pkg)
        sys.path.insert(0, ice_pkg)
        sys.path.insert(0, gl_pkg)
        from fuse import build_ice_input, ice_candidates
        from gl_fuse import rerank_multi, run_gl

        top_n, lam = int(gl_cfg.get("top_n", 40)), float(gl_cfg.get("lam", 1.0))
        adducts = set(gl_cfg.get("adducts", ["[M+H]+"]))
        protect = bool(gl_cfg.get("protect_hits", False))
        budget = min(float(gl_cfg.get("budget_s", 4000)), 9 * 3600 - elapsed_s - 2700)
        lists = {}
        extra = extra or {}
        for mid, smi in rows:
            s = (smi.split(";") + list(extra.get(mid, [])))[:top_n]
            if len(s) >= 2 and all(x and x != LAST_RESORT for x in s):
                lists[mid] = (s, [_formula(x) for x in s])
        cands = {m: ice_candidates(s, f, top_n) for m, (s, f) in lists.items()}
        cands = {m: c for m, c in cands.items() if c}
        items = build_ice_input(test, cands)
        items = [dict(it, spectra=[sp for sp in it["spectra"] if sp.get("adduct") in adducts])
                 for it in items]  # fmt: skip
        items = [it for it in items if it["spectra"]]
        print(f"GLACIER: {len(items)} molecules with {sorted(adducts)} spectra, "
              f"{sum(len(it['cands']) for it in items)} candidates, budget {budget:.0f}s, "
              f"lam {lam}, top {top_n}, protect_hits {protect}, package {gl_pkg}",
              flush=True)  # fmt: skip
        if budget < 600 or not items:
            print("GLACIER: no time or no input, order kept", flush=True)
            return rows
        gl = run_gl(gl_pkg, items, workdir="/tmp/gl_work", device=gl_cfg.get("device", "cuda"),
                    budget_s=budget, site="/tmp/ice_site", wheels=os.path.join(ice_pkg, "wheels"),
                    extra_args=["--any-rdkit"])  # fmt: skip
        new, n_moved, n_top1 = [], 0, 0
        for mid, smi in rows:
            sc = gl.get(str(mid))
            if mid in lists and sc:
                full = smi.split(";")
                s, f = lists[mid]
                if protect:  # close to our ICEBERG behaviour: rank 1 (the hit, if any) never moves
                    f = [x if i else "_fixed0" for i, x in enumerate(f)]
                rank_sc = [1.0 / (3 + r) for r in range(1, len(s) + 1)]
                order = rerank_multi(s, None, rank_sc, f, [sc], [lam], top_n=top_n)
                n_moved += order != list(range(len(s)))
                n_top1 += order[0] != 0
                smi = ";".join(([s[i] for i in order] + full[len(s):])[:25])
            new.append((mid, smi))
        n_sc = sum(1 for v in gl.values() if v and any(x is not None for x in v.values()))
        print(f"GLACIER: {n_sc} molecules scored, {n_moved} lists re-ordered, rank 1 changed in "
              f"{n_top1}, {time.time() - t0:.0f}s", flush=True)  # fmt: skip
        return new
    except Exception as e:  # the probe must never cost the submission
        print(f"GLACIER failed ({type(e).__name__}: {e}), order kept", flush=True)
        return rows


def run(
    test_path: str,
    artifacts: str,
    out_path: str,
    cfg: BaselineConfig | dict | None = None,
    limit: int | None = None,
    db_path: str | None = None,
) -> pd.DataFrame:
    if isinstance(cfg, BaselineConfig):
        cfg = cfg.to_dict()
    cfg = dict(cfg or {})
    # cfg "db": artifacts subdirectory with candidates.parquet (+ fingerprints, cid_meta):
    # "db" (2.84M literature/COCONUT/train structures) or "db_full" (90M, full PubChem)
    db_dir = cfg.pop("db", "db")
    # LB probe: "hits" keeps predictions only for molecules with a library hit (others get the
    # always-wrong "C"), "nohits" the complement. The hidden test is only seen by Kaggle's rerun,
    # so this is the one way to decompose the LB score into class-1 and class-2/3 parts.
    probe = cfg.pop("probe", "")
    # cfg "limit": first N molecules only (diagnostic runs on Kaggle; the CLI --limit wins)
    limit = limit or cfg.pop("limit", None)
    # cfg "holdout_ik14": file with one metric IK14 per line. Those structures' spectra leave the
    # library and the analog index and their depositor flags are masked (= the evaluator's c2), so
    # the Kaggle pipeline can be scored on validation queries written in test.parquet format
    # (scripts/parity_test.py) and compared with evaluate.py on the same queries.
    holdout = cfg.pop("holdout_ik14", "")
    # cfg "holdout_rows": file with one library row index per line (np-h c1: only the query
    # spectra themselves leave the library; the structure's other spectra stay)
    holdout_rows = cfg.pop("holdout_rows", "")
    # cfg "holdout_main_only" (validation c2-out, 6 Dec): these structures also leave the main
    # candidate pool but stay in tier 2 (= an answer outside the curated pool, as on the LB)
    holdout_main = cfg.pop("holdout_main_only", "")
    # cfg "perturb" (input controls, 6 Dec): "no_ce" blanks every collision energy; "one_spectrum"
    # keeps one spectrum per molecule; "scramble" swaps the peak lists between spectra of
    # different molecules (precursor, adduct and mode stay): a negative control that must
    # collapse the score if the lists are driven by the spectra (popped here, before build_ranker)
    perturb = cfg.pop("perturb", "")
    # cfg "strict" (default on): validate the test file upfront and report empty / short answer
    # lists loudly (warnings since 2026-11-20: the run never crashes on input or one molecule)
    strict = bool(cfg.pop("strict", True))
    if cfg.get("ranker", "baseline") in ("learned", "fusion") and db_path:
        print("learned ranker: fingerprints are aligned with the DB directory; ignoring --db")
        db_path = None
    t0 = time.time()
    art = Path(artifacts)
    # cfg "library_extra": external library dirs under artifacts/ (MassBank, GNPS ...) searched
    # next to the train library; their structures can be emitted as hits like train structures
    lib_extra = [str(art / x) for x in cfg.pop("library_extra", [])]
    lib = SpectralLibrary(str(art / "library"), extra=lib_extra)
    lib.set_mask(~library_junk(lib.meta))
    if lib_extra:
        print(f"external libraries: {lib_extra} ({int(lib.is_extra.sum()):,} spectra)", flush=True)
    pcfg = io.PreprocessConfig(
        **json.loads((art / "library/config.json").read_text())["preprocess"]
    )
    db = CandidateDB(db_path or str(art / db_dir / "candidates.parquet"))
    print(f"candidate DB: {len(db):,} structures ({db_path or 'artifacts/' + db_dir})", flush=True)
    # cfg "db_keep": restrict candidates to rows with any of these flags, e.g. ["in_train",
    # "in_coconut"] = the public engines' 0.7M pool (no PubChem-only structures)
    db_keep = cfg.pop("db_keep", [])
    if db_keep:
        print(f"candidate pool restricted to {db_keep}: {db.restrict(db_keep):,} rows", flush=True)
    # cfg "pool_mask": artifacts path of a boolean .npy aligned with the DB rows; replaces db_keep
    # (026j: train minus enveda-180-only synthetics, + COCONUT, + NP-database depositors)
    pool_mask = cfg.pop("pool_mask", "")
    if pool_mask:
        pm = np.load(art / pool_mask)
        if pm.dtype == np.uint8 and len(pm) == (len(db) + 7) // 8:  # np.packbits (90M-row DB)
            pm = np.unpackbits(pm)[: len(db)]
        if len(pm) != len(db):
            raise ValueError(f"pool mask {pool_mask}: {len(pm):,} rows vs DB {len(db):,}")
        db.keep = pm.astype(bool)
        print(f"pool mask {pool_mask}: {int(db.keep.sum()):,} rows", flush=True)
    keep_mask = db.keep
    # cfg "pool_strict" (LB probe 027d, 27 Nov): the pool restriction is never lifted (no
    # unrestricted window passes, no nearest-mass fill), so lists hold pool rows only
    pool_strict = bool(cfg.pop("pool_strict", False))
    if pool_strict:
        print("pool strict: no unrestricted passes, no nearest-mass fill", flush=True)
    if probe:
        print(f"LB PROBE: predictions kept only for molecules with {probe}", flush=True)
    # cfg "iceberg" (LB probe, 2026-11-25): {"lam", "top_n", "budget_s", "device"}. After all
    # molecules are ranked, same-formula groups in each list's top_n are re-sorted by
    # z(our score) + lam * z(ICEBERG entropy similarity), using the public casmi26-iceberg package
    # (ms-pred ICEBERG, MassSpecGym weights) attached to the notebook; any failure keeps our order
    ice_cfg = cfg.pop("iceberg", None)
    # cfg "glacier" (029e, 30 Nov; the public 0.485 stack's final pass, frozen cells 41/45 of
    # 012): {"lam", "top_n", "budget_s", "device", "adducts", "protect_hits"}. GLACIER (ms-pred,
    # MassSpecGym weights, public casmi26-glacier) scores the top_n against the [M+H]+ spectra
    # only; same-formula groups are re-sorted by z(list score) + lam * z(GLACIER), where the list
    # score is the rank score 1 / (3 + rank) as in their fusion. protect_hits False (default, as
    # theirs): library hits and
    # fill entries move too; True = our ICEBERG behaviour (they never move). Needs the ICEBERG
    # package too (input builder + wheels). Any failure keeps our order.
    gl_cfg = cfg.pop("glacier", None)
    safe_s = float(cfg.pop("time_safe_s", TIME_SAFE_S))  # time guard threshold (s after start)
    st = load_structures(str(art / "library"), lib_extra)
    ranker = build_ranker(art, lib, db, st, cfg, db_dir)
    if ice_cfg and hasattr(ranker, "dump_top"):
        ranker.dump_top = int(ice_cfg.get("top_n", 40))
    if gl_cfg and hasattr(ranker, "dump_top"):  # GLACIER re-sorts deeper than 25 (theirs: 40)
        ranker.dump_top = max(ranker.dump_top, int(gl_cfg.get("top_n", 40)))
    learned = ranker.__class__.__name__ in (
        "LearnedRanker",
        "FusionRanker",
        "TieredRanker",
        "PhysicsRanker",
    )
    base_cfg = ranker.cfg
    if holdout or holdout_rows:
        hold = set(Path(holdout).read_text().split()) if holdout else set()
        fz = getattr(ranker, "fz", None)
        base = fz.base if fz is not None else getattr(ranker, "base", ranker)
        mask = ~library_junk(lib.meta) & ~lib.meta.ik14.isin(hold).to_numpy()
        if holdout_rows:
            hr = np.array(Path(holdout_rows).read_text().split(), dtype=np.int64)
            mask[hr[hr < len(mask)]] = False
            print(f"PARITY: {len(hr):,} query spectra removed from the library", flush=True)
        lib.set_mask(mask, exclude_extra_ik14=hold)
        base.mask_spectral_std = {s for k in hold for s in base.std_of.get(k, [])}
        if getattr(ranker, "tier2", None) is not None:
            ranker.tier2.base.mask_spectral_std = base.mask_spectral_std
        if fz is not None and fz.analog is not None:
            fz.analog.set_mask(mask, hold)
        if getattr(ranker, "analog", None) is not None:  # learned ranker's vote index (026w)
            ranker.analog.set_mask(mask, hold)
        print(
            f"PARITY: {len(hold):,} held-out structures removed from the library"
            f" ({int(mask.sum()):,} spectra left), analog index and depositor flags",
            flush=True,
        )
    if holdout_main:
        hm = set(Path(holdout_main).read_text().split())
        fz = getattr(ranker, "fz", None)
        base = fz.base if fz is not None else getattr(ranker, "base", ranker)
        ex = {s for k in hm for s in base.std_of.get(k, [k])}
        base.exclude_std = set(base.exclude_std) | ex
        print(f"c2-out: {len(hm):,} structures ({len(ex):,} DB keys) left the main pool",
              flush=True)
    print(f"loaded artifacts in {time.time() - t0:.0f}s (memory {mem_gb()})", flush=True)

    test = io.load_test(test_path)
    if perturb:
        test = perturb_test(test, perturb)
    if strict:
        try:
            print(f"STRICT: input checks passed {validate_test(test)}", flush=True)
        except InputDataError as e:  # report, do not crash: the lists below still get filled
            print(f"WARNING (strict input check): {e}", flush=True)
    else:
        print("strict mode OFF: fallbacks are silent", flush=True)
    groups = list(test.groupby("molecule_id", sort=False))
    if limit:
        groups = groups[:limit]
    rows, diag, t1 = [], [], time.time()
    ice_lists = {}  # mid -> (smiles, scores, formulas) of the final list (ICEBERG probe)
    gl_extra = {}  # mid -> window candidates beyond the final 25 (GLACIER re-sorts the top 40)
    n_strong = 0  # probe weak/strong: molecules in the strong stratum
    n_errors = n_filled_nearest = n_last_resort = 0
    guarded, t_warm = False, None  # t_warm: clock after the warm-up molecules (rate excludes them)
    for i, (mid, g) in enumerate(groups, 1):
        # 11 Dec: 038e/g/h (three different Tally models) all scored exactly 0.303 on the LB while
        # 038b (same pipeline, no guard) scored 0.396: the guard fired at molecule 6 on the hidden
        # test, because the rate over the first 5 molecules includes the cold start (tier-2 DB,
        # first torch calls) and overestimates the run. Now: the rate excludes the first
        # GUARD_WARMUP molecules, the first check is at GUARD_FIRST and it is repeated at every
        # progress line; the projection is printed so a commit run shows it.
        if i == GUARD_WARMUP + 1:
            t_warm = time.time()
        if not guarded and i > GUARD_FIRST and (i % PROGRESS_EVERY == 0 or i == GUARD_FIRST + 1):
            rate = (time.time() - t_warm) / (i - 1 - GUARD_WARMUP)
            cheap = time_guard(base_cfg, time.time() - t0, rate, len(groups) - i + 1, safe_s)
            if cheap is not None:
                base_cfg, guarded = cheap, True
                h = (time.time() - t0) / 3600
                print(f"TIME GUARD at molecule {i}/{len(groups)} ({h:.2f} h, {rate:.1f}"
                      " s/molecule): rescorers off for the remaining molecules", flush=True)
        if i % PROGRESS_EVERY == 0 or i == 1 or i == GUARD_FIRST + 1:
            el = time.time() - t1
            warm = t_warm is not None and i > GUARD_WARMUP + 1
            rate = (time.time() - t_warm) / (i - 1 - GUARD_WARMUP) if warm else el / max(i - 1, 1)
            proj = (time.time() - t0 + rate * (len(groups) - i + 1)) / 3600
            print(
                f"  {i}/{len(groups)} molecules, {el:.0f}s ({el / max(i - 1, 1):.1f} s/molecule),"
                f" projected end {proj:.2f} h (guard {safe_s / 3600:.2f} h), memory {mem_gb()},"
                f" now {mid}",
                flush=True,
            )
        out, info, seen, ppm, fill_ppm = [], {}, set(), FALLBACK_PPM[0], None
        try:
            spectra = io.preprocess_frame(g, pcfg)
            modes = g.ionization_mode.to_numpy()
            extra = (g.collision_energy_ev.tolist(), g.instrument_type.tolist()) if learned else ()
        except Exception as e:
            n_errors += 1
            print(f"WARNING {mid}: preprocessing failed ({type(e).__name__}: {e})", flush=True)
            spectra = None
        n_want = getattr(base_cfg, "n_out", 25)
        # widen the window until the list is full (new structures appended); a restricted pool
        # (db_keep) is lifted only for the slots it cannot fill (hidden-test 016 crashed on
        # molecules with no train/COCONUT structure within 100 ppm)
        passes = [(p, True) for p in FALLBACK_PPM]
        if keep_mask is not None and not pool_strict:
            passes += [(p, False) for p in FALLBACK_PPM]
        for p, restricted in passes if spectra is not None else []:
            db.keep = keep_mask if restricted else None
            ranker.cfg = replace(base_cfg, ppm=p)
            try:
                o, inf = ranker.rank(
                    g.precursor_mz.to_numpy(), g.adduct.tolist(), spectra, modes, *extra
                )
            except Exception as e:  # one molecule must never stop the run
                n_errors += 1
                print(f"WARNING {mid}: ranker failed at {p} ppm ({type(e).__name__}: {e})")
                continue
            if not out and o:
                info, ppm = inf, p
            elif o:
                fill_ppm = p
            for smi in o:
                k = chem.inchikey14(smi) or smi
                if k not in seen and len(out) < n_want:
                    seen.add(k)
                    out.append(smi)
            if len(out) >= n_want:
                break
        db.keep = keep_mask
        if len(out) < n_want and not pool_strict:
            try:
                n_nearest = fill_nearest(
                    db,
                    fallback_mass(g.precursor_mz.to_numpy(), g.adduct.tolist()),
                    out,
                    seen,
                    n_want,
                )
                if n_nearest:
                    n_filled_nearest += 1
            except Exception as e:
                n_errors += 1
                print(f"WARNING {mid}: nearest-mass fill failed ({type(e).__name__}: {e})")
        if not out:
            out = [LAST_RESORT]
            n_last_resort += 1
        if probe in ("hits", "nohits") and (info.get("n_hits", 0) > 0) != (probe == "hits"):
            out = []
        if probe in ("weak", "strong"):  # public-notebook stratum (review 3): best library cosine
            neg = any(str(m).lower().startswith("neg") for m in g.ionization_mode)
            strong = info.get("best_cos", 0.0) >= 0.825 or neg  # >= 0.825 or any negative spectrum
            n_strong += strong
            if strong != (probe == "strong"):
                out = []
        if probe in ("neg", "poshit"):  # split of the strong stratum (026y follow-up, 27 Nov)
            neg = any(str(m).lower().startswith("neg") for m in g.ionization_mode)
            keep = neg if probe == "neg" else (not neg and info.get("best_cos", 0.0) >= 0.825)
            n_strong += keep
            if not keep:
                out = []
        rows.append((mid, ";".join(out) if out else LAST_RESORT))
        if gl_cfg and out:
            seen = set(out)
            seen_ik = {k for smi, _, k in info.get("top", []) if smi in seen}
            gl_extra[mid] = [smi for smi, _, k in info.get("top", [])
                             if smi not in seen and k not in seen_ik]  # fmt: skip
        if ice_cfg and out:
            pairs = zip(info.get("top", []), info.get("top_formula", []), strict=False)
            top = {smi: (sc, f) for (smi, sc, _), f in pairs}
            # library hits / fill entries get unique keys: they never move
            ice_lists[mid] = (
                list(out),
                [top[s][0] if s in top else 0.0 for s in out],
                [top[s][1] if s in top else f"_fixed{j}" for j, s in enumerate(out)],
            )
        # per-molecule diagnostics (what the test looks like to the pipeline; no labels involved)
        diag.append(
            {
                "molecule_id": mid,
                "n_spectra": len(g),
                "n_peaks": int(sum(len(mz) for mz, _ in spectra)),
                "mode": "".join(sorted({m[0] for m in modes})),
                "adducts": ",".join(sorted(set(g.adduct.tolist()))),
                "precursor_mz": float(g.precursor_mz.median()),
                "ppm": ppm,
                "fill_ppm": fill_ppm,
                "n_out": len(out),
                **{k: v for k, v in info.items() if k != "fusion"},
            }
        )
    ranker.cfg = base_cfg
    dg = pd.DataFrame(diag)
    short = float((dg.n_out < 25).mean()) if len(dg) and not probe else 0.0
    print(
        f"lists filled from a wider window: {int(dg.fill_ppm.notna().sum())}; from the nearest "
        f"masses: {n_filled_nearest}; caffeine (last resort): {n_last_resort}; errors caught: "
        f"{n_errors}; short: {short:.1%}",
        flush=True,
    )
    xs = getattr(ranker, "xpol_stats", None)
    if xs:
        print(f"cross-polarity term: {xs[0]} molecules with negative spectra, {xs[1]} with "
              f"candidates scored, {xs[2]} candidates (counts ranker calls: a molecule re-ranked "
              "from a wider window counts twice)", flush=True)  # fmt: skip
    if probe in ("weak", "strong", "neg", "poshit"):
        print(f"LB PROBE {probe}: {n_strong} of {len(rows)} molecules in the strong stratum"
              " (best library cosine >= 0.825 or a negative spectrum)", flush=True)  # fmt: skip
    if strict and short > MAX_SHORT_LISTS:  # report only: a degraded list beats a crash
        print(f"WARNING: {short:.1%} of molecules have fewer than 25 guesses", flush=True)
    if ice_cfg and ice_lists:
        rows = iceberg_rerank(rows, ice_lists, test, ice_cfg, time.time() - t0)
    if gl_cfg:
        rows = glacier_rerank(rows, test, gl_cfg, time.time() - t0, gl_extra)
    sub = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    sub.to_csv(out_path, index=False)
    diag_path = Path(out_path).with_name("diagnostics.csv")
    dg.to_csv(diag_path, index=False)
    print(f"diagnostics -> {diag_path}", flush=True)
    dt = time.time() - t1
    print(
        f"{len(sub)} molecules in {dt:.0f}s ({dt / max(len(sub), 1):.2f} s/molecule); "
        f"total {time.time() - t0:.0f}s -> {out_path}",
        flush=True,
    )
    return sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/raw/test.parquet")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--db", default=None, help="candidate DB parquet (default: <artifacts>/db)")
    ap.add_argument(
        "--cfg", default="", help='JSON, e.g. {"ranker": "learned", "prior_weight": 0.2}'
    )
    args = ap.parse_args()
    cfg = json.loads(args.cfg) if args.cfg else None
    run(args.test, args.artifacts, args.out, cfg=cfg, limit=args.limit, db_path=args.db)


if __name__ == "__main__":
    main()

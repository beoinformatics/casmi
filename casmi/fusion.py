"""Phase 5 fusion: one learned reranker over library hits and DB-window candidates.

Every structure in the ±ppm DB window is a candidate (library hits are mapped onto their DB rows
through the structure table), and each gets one feature row:

  spectral   lib_cos, lib_hit, lib_rank, q_lib_max, q_n_hits      (library cosine evidence)
             sim_mean, sim_max, sim_z, sim_rank, sim_gap          (contrastive model)
  mass       ppm, abs_ppm, q_log_window
  document.  in_coconut, log_n_pmid, log_n_cids, coconut_np, dep_spectral, dep_np,
             log_n_sid, log_n_syn                                  (PubChem / COCONUT metadata)
  formula    formula_share, formula_rank                           (casmi.formula)
  fragment   frag_share, frag_share_w, frag_n_frac, frag_comp      (casmi.fragment; top-K by
             model score + library hits only, NaN elsewhere; frag_comp = intensity share
             in complementary peak pairs, the two halves of one cleavage)
  query      n_spectra, log_mass, positive

A LightGBM ranker trained on validation queries (scripts/build_fusion_data.py, train_fusion.py)
turns the rows into one score, so "how much to trust the prior" is decided per candidate from
the evidence rather than by a global weight.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from casmi import chem
from casmi.candidates.analog import AnalogIndex, vote_features
from casmi.candidates.baseline import query_mass
from casmi.candidates.generate import GenerateConfig, generate_candidates
from casmi.candidates.learned import SPECTRAL_FLAGS, LearnedRanker, _ce_float
from casmi.energy import energy_features, energy_levels
from casmi.formula import FormulaScorer
from casmi.fragment import FragmentScorer
from casmi.models import featurize as F

FEATURES = [
    "lib_cos",
    "lib_hit",
    "lib_rank",
    "q_lib_max",
    "q_n_hits",
    "sim_mean",
    "sim_max",
    "sim_z",
    "sim_rank",
    "sim_gap",
    "ppm",
    "abs_ppm",
    "q_log_window",
    "in_coconut",
    "log_n_pmid",
    "log_n_cids",
    "coconut_np",
    "dep_spectral",
    "dep_np",
    "log_n_sid",
    "log_n_syn",
    "formula_share",
    "formula_rank",
    "frag_share",
    "frag_share_w",
    "frag_n_frac",
    "frag_comp",
    "frag_charge",  # mean P(the explaining half keeps the charge) over depth-1 explained peaks
    "frag_share_p",  # frag_share_w with depth-1 explanations weighted by 2 * that probability
    "n_spectra",
    "log_mass",
    "positive",
    # analog propagation (casmi.candidates.analog): spectral neighbours within +-200 Da vote
    # by structural similarity; zeros when no analog index is attached
    "an_vote",
    "an_vote_rank",
    "an_vote_gap",
    "an_top1_tan",
    "an_max_tan",
    "q_an_max_sim",
    "q_an_n",
    "q_an_shift",
    "an_generated",
    # forward (cleavage) model: cosine of the simulated spectrum, top-K by model score + hits,
    # [M+-H] spectra only, <= rerank_max_heavy heavy atoms; NaN where not scored or no model
    "fwd_cos",
    # energy-resolved fragmentation (casmi.energy): first-appearance collision energy vs cleavage
    # depth under the candidate, on the same top-K rows; NaN with < 2 energies (q_ce_n = 0)
    "ce_order",
    "ce_low_share",
    "q_ce_n",
    # factorised forward model (casmi.models.ffm: proton x cleavage factors, depth 1), same rows
    "ffm_cos",
    "ffm_share",
]
ANALOG_FEATURES = [f for f in FEATURES if f.startswith(("an_", "q_an_"))]


@dataclass(frozen=True)
class FusionConfig:
    ppm: float = 10.0
    tol: float = 0.01
    hit_threshold: float = 0.7
    max_per_struct: int = 64
    frag_top_k: int = 20  # fragment-score the top-K by model score (+ library hits)
    frag_max_spectra: int = 4
    formula_max_spectra: int = 8
    analog_power: float = 4.0  # analog weights = similarity ** power
    analog_exact_rows: int = 0  # exact modified-cosine re-scoring of the best proxy rows (0 = off)
    analog_w_inst: float = 0.0  # AnalogConfig.w_inst (instrument-family comparability)
    analog_ce_tau: float = 0.0  # AnalogConfig.ce_tau (collision-energy comparability)
    generate: bool = False  # analog-derived candidates (casmi.candidates.generate) join the window
    diversity: float = 0.0  # diversity-aware slot allocation (casmi.candidates.slots)
    # documentation prior added to the booster's score at ranking time (the 003 rule:
    # in_coconut + log1p(n_pmid) / 5), so a fusion trained without documentation features can
    # still be combined with it, with a weight tuned separately
    prior_weight: float = 0.0
    n_out: int = 25

    def to_dict(self) -> dict:
        return asdict(self)


def _rank_desc(x: np.ndarray) -> np.ndarray:
    """1 = largest; ties get the same (minimum) rank."""
    order = np.argsort(-x, kind="stable")
    r = np.empty(len(x), dtype=np.int64)
    r[order] = np.arange(1, len(x) + 1)
    return r


class FusionFeaturizer:
    def __init__(
        self,
        learned: LearnedRanker,
        cfg: FusionConfig = FusionConfig(),
        formula: FormulaScorer | None = None,
        fragment: FragmentScorer | None = None,
        analog: AnalogIndex | None = None,
        ffm=None,
    ):
        """``analog``: an AnalogIndex built over the same library layout (train, then the same
        external libraries) as ``learned.base.lib``; without it the an_* features are zero.
        ``ffm``: casmi.models.ffm.FactorisedForward; without it ffm_* are NaN."""
        self.learned, self.cfg = learned, cfg
        self.base = learned.base
        self.analog = analog
        self.ffm = ffm
        if analog is not None:
            analog.cfg = replace(
                analog.cfg,
                exact_top_rows=cfg.analog_exact_rows,
                w_inst=cfg.analog_w_inst,
                ce_tau=cfg.analog_ce_tau,
            )
        self.formula = formula or FormulaScorer()
        # bounded cache: the 50k default grew ~100 MB per query and killed 30 GB kernels
        self.fragment = fragment or FragmentScorer(cache_size=512)

    @torch.no_grad()
    def candidates(self, precursor_mz, adducts, spectra, modes, ces, instruments) -> pd.DataFrame:
        """One row per window candidate: ik14 (DB), smiles, features."""
        cfg, base = self.cfg, self.base
        m = query_mass(precursor_mz, adducts)
        scores = base.lib.score_structures(
            spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol, max_per_struct=cfg.max_per_struct
        )
        win = base.db.query(m, ppm=cfg.ppm)
        if base.exclude_std:
            win = win[~win.ik14.isin(base.exclude_std)]
        if base.mask_spectral_std and SPECTRAL_FLAGS[0] in win:
            # validation c2/c3: the held-out structure has "no public spectra" by construction
            # (leak rule, 006); without this the depositor flag identifies the answer
            mk = win.ik14.isin(base.mask_spectral_std).to_numpy()
            win = win.assign(
                **{c: np.where(mk, 0, win[c].to_numpy()) for c in SPECTRAL_FLAGS if c in win}
            )
        # ---- analogs (spectral neighbours within +-window Da; held-out structures are masked)
        an, asmi = pd.Series(dtype=float), []
        if self.analog is not None:
            lib = base.lib if cfg.analog_exact_rows else None
            an = self.analog.analogs(
                spectra, precursor_mz, modes, m, lib=lib, ces=ces, instruments=instruments
            )
            asmi = [base.smiles_of.get(k) for k in an.index]
            ok = [j for j, x in enumerate(asmi) if x]
            an, asmi = an.iloc[ok], [asmi[j] for j in ok]
        # ---- analog-derived candidates: biotransformations of strong analogs whose mass shift
        # to the query matches a known modification; metric ik14, no documentation, index < 0
        if cfg.generate and len(an):
            amass = [self.analog.mass_of_ik.get(k, np.nan) for k in an.index]
            gen = generate_candidates(asmi, an.to_numpy(), amass, m, GenerateConfig(ppm=cfg.ppm))
            if len(gen):
                gen = gen[~gen.smiles.isin(set(win.smiles))]
            if len(gen):
                keep = ("ik14", "smiles", "formula", "mass")
                gen = gen[list(keep)].assign(**{c: 0 for c in win.columns if c not in keep})
                gen.index = -np.arange(1, len(gen) + 1)
                win = pd.concat([win, gen.astype({c: win[c].dtype for c in win.columns})])
        if not len(win):
            return pd.DataFrame(columns=["ik14", "smiles", *FEATURES])
        n = len(win)
        is_gen = win.index.to_numpy() < 0
        feat: dict[str, np.ndarray] = {}

        # ---- library evidence, mapped metric ik14 -> standard ik14 rows
        lib_cos = np.zeros(n)
        if len(scores):
            cos_of_std: dict[str, float] = {}
            for k, s in scores.items():
                for std in base.std_of.get(k, []):
                    cos_of_std[std] = max(s, cos_of_std.get(std, 0.0))
            lib_cos = win.ik14.map(cos_of_std).fillna(0.0).to_numpy(float)
        feat["lib_cos"] = lib_cos
        feat["lib_hit"] = (lib_cos > 0).astype(float)
        lr = _rank_desc(lib_cos).astype(float)
        lr[lib_cos <= 0] = 100.0
        feat["lib_rank"] = lr
        feat["q_lib_max"] = np.full(n, float(scores.max()) if len(scores) else 0.0)
        feat["q_n_hits"] = np.full(n, float((scores >= cfg.hit_threshold).sum()))

        # ---- contrastive model
        s = self.learned.embed_spectra(spectra, precursor_mz, adducts, modes, ces, instruments)
        packed = np.zeros((n, self.learned.fp.shape[1]), np.uint8)
        packed[~is_gen] = np.asarray(self.learned.fp[win.index.to_numpy()[~is_gen]])
        for i in np.flatnonzero(is_gen):
            fp = F.fingerprint(win.smiles.iat[i])
            if fp is not None:
                packed[i] = fp
        bits = torch.from_numpy(F.unpack(packed))
        mol = self.learned.model.mol(bits.to(self.learned.device))
        sim = (s @ mol.T).cpu().numpy()  # (S, W)
        sim_mean, sim_max = sim.mean(0), sim.max(0)
        feat["sim_mean"], feat["sim_max"] = sim_mean, sim_max
        sd = sim_mean.std()
        feat["sim_z"] = (sim_mean - sim_mean.mean()) / sd if sd > 1e-9 else np.zeros(n)
        feat["sim_rank"] = _rank_desc(sim_mean).astype(float)
        feat["sim_gap"] = sim_mean.max() - sim_mean

        # ---- mass
        ppm = (win.mass.to_numpy(float) - m) / m * 1e6
        feat["ppm"], feat["abs_ppm"] = ppm, np.abs(ppm)
        feat["q_log_window"] = np.full(n, np.log1p(n))

        # ---- documentation
        def col(name, default=np.nan):
            return win[name].to_numpy(float) if name in win else np.full(n, default)

        feat["in_coconut"] = col("in_coconut", 0.0)
        feat["log_n_pmid"] = np.log1p(col("n_pmid", 0.0))
        feat["log_n_cids"] = np.log1p(col("n_cids", 0.0))
        feat["coconut_np"] = col("coconut_np")
        feat["dep_spectral"] = col("dep_spectral", 0.0)
        feat["dep_np"] = col("dep_np", 0.0)
        feat["log_n_sid"] = np.log1p(col("n_sid", 0.0))
        feat["log_n_syn"] = np.log1p(col("n_syn", 0.0))

        # ---- formula-level explanation (one score per distinct formula)
        kf = cfg.formula_max_spectra
        fsc = self.formula.score_formulas(
            win.formula.dropna().unique().tolist(), spectra[:kf], precursor_mz[:kf], adducts[:kf]
        )
        feat["formula_share"] = win.formula.map(fsc).to_numpy(float)
        # rank among the window's distinct formulas (1 = best explained)
        fnames = list(fsc)
        frank = _rank_desc(np.nan_to_num(np.array([fsc[f] for f in fnames]), nan=-1.0))
        feat["formula_rank"] = win.formula.map(
            dict(zip(fnames, frank.astype(float), strict=True))
        ).to_numpy()

        # ---- structure-level fragmentation for the top-K by model score and library hits
        smiles = win.smiles.to_numpy()
        kq = cfg.frag_max_spectra
        sel = np.zeros(n, dtype=bool)
        sel[np.argsort(-sim_mean, kind="stable")[: cfg.frag_top_k]] = True
        sel |= lib_cos > 0
        ce_f = [_ce_float(v) for v in ces] if ces is not None else [-1.0] * len(spectra)
        fs = {
            k: np.full(n, np.nan)
            for k in ("share", "share_w", "share_p", "n_frac", "comp", "charge")
        }
        for i in np.flatnonzero(sel):
            r = self.fragment.score(
                smiles[i], spectra[:kq], precursor_mz[:kq], adducts[:kq], ces=ce_f[:kq]
            )
            for k in fs:
                fs[k][i] = r[k]
        feat["frag_share"], feat["frag_share_w"] = fs["share"], fs["share_w"]
        feat["frag_n_frac"], feat["frag_comp"] = fs["n_frac"], fs["comp"]
        feat["frag_charge"], feat["frag_share_p"] = fs["charge"], fs["share_p"]

        # ---- energy-resolved fragmentation on the same rows (casmi.energy)
        q_ce_n = energy_levels(adducts, ce_f)
        ce_order, ce_low = np.full(n, np.nan), np.full(n, np.nan)
        if q_ce_n >= 2:
            for i in np.flatnonzero(sel):
                r = energy_features(self.fragment, smiles[i], spectra, precursor_mz, adducts, ce_f)
                ce_order[i], ce_low[i] = r["ce_order"], r["ce_low_share"]
        feat["ce_order"], feat["ce_low_share"] = ce_order, ce_low
        feat["q_ce_n"] = np.full(n, float(q_ce_n))

        # ---- forward model on the same rows (cleavage GNN; casmi.models.cleavage.ForwardScorer)
        fwd_cos = np.full(n, np.nan)
        fwd = getattr(self.learned, "fwd", None)
        if fwd is not None:
            lcfg = self.learned.cfg
            fk = ces[:kq] if ces is not None else [-1.0] * len(spectra[:kq])
            fce = [_ce_float(v) for v in fk]
            fsel = [
                i
                for i in range(len(spectra[:kq]))
                if not lcfg.rerank_adducts or adducts[i] in lcfg.rerank_adducts
            ]
            if fsel:
                fsp = [spectra[i] for i in fsel]
                fpm = np.asarray([precursor_mz[i] for i in fsel], float)
                fad = [adducts[i] for i in fsel]
                fce = [fce[i] for i in fsel]
                for i in np.flatnonzero(sel):
                    if lcfg.rerank_max_heavy:
                        mol_i = Chem.MolFromSmiles(smiles[i])
                        if mol_i is None or mol_i.GetNumAtoms() > lcfg.rerank_max_heavy:
                            continue
                    fwd_cos[i] = fwd.score(smiles[i], fsp, fpm, fad, fce)
        feat["fwd_cos"] = fwd_cos

        # ---- factorised forward model on the same rows (casmi.models.ffm)
        ffm_cos, ffm_share = np.full(n, np.nan), np.full(n, np.nan)
        if self.ffm is not None:
            for i in np.flatnonzero(sel):
                ffm_cos[i] = self.ffm.score(
                    smiles[i], spectra[:kq], precursor_mz[:kq], adducts[:kq], ce_f[:kq]
                )
                ffm_share[i] = self.ffm.score_share(
                    smiles[i], spectra[:kq], precursor_mz[:kq], adducts[:kq], ce_f[:kq]
                )
        feat["ffm_cos"], feat["ffm_share"] = ffm_cos, ffm_share

        # ---- analog propagation
        an_vote = top1 = tmax = np.zeros(n)
        an_max_sim = an_n = an_shift = 0.0
        if len(an):
            an_vote, top1, tmax = vote_features(smiles, an, asmi, cfg.analog_power)
            an_max_sim, an_n = float(an.iloc[0]), float(len(an))
            an_shift = abs(m - self.analog.mass_of_ik.get(an.index[0], m))
        feat["an_generated"] = is_gen.astype(float)
        feat["an_vote"], feat["an_top1_tan"], feat["an_max_tan"] = an_vote, top1, tmax
        feat["an_vote_rank"] = _rank_desc(an_vote).astype(float)
        feat["an_vote_gap"] = an_vote.max() - an_vote
        feat["q_an_max_sim"] = np.full(n, an_max_sim)
        feat["q_an_n"] = np.full(n, an_n)
        feat["q_an_shift"] = np.full(n, an_shift)

        # ---- query-level
        feat["n_spectra"] = np.full(n, float(len(spectra)))
        feat["log_mass"] = np.full(n, np.log(m))
        feat["positive"] = np.full(n, float(chem.parse_adduct(adducts[0]).charge > 0))

        out = pd.DataFrame(feat, index=win.index)
        out.insert(0, "smiles", smiles)
        out.insert(0, "ik14", win.ik14.to_numpy())
        return out


def with_prior(score: np.ndarray, cand: pd.DataFrame, weight: float) -> np.ndarray:
    """z(score within the window) + weight * (in_coconut + log1p(n_pmid) / 5): the booster's
    lambdarank scores have no fixed scale, so they are standardised per query first."""
    sd = score.std()
    z = (score - score.mean()) / sd if sd > 1e-9 else np.zeros_like(score)
    prior = cand.in_coconut.to_numpy(float) + cand.log_n_pmid.to_numpy(float) / 5
    return z + weight * prior


class FusionRanker:
    def __init__(self, featurizer: FusionFeaturizer, booster, features: list[str] | None = None):
        self.fz, self.booster = featurizer, booster
        self.features = features or FEATURES

    @property
    def cfg(self) -> FusionConfig:  # the pipeline widens ppm through ranker.cfg
        return self.fz.cfg

    @cfg.setter
    def cfg(self, value: FusionConfig) -> None:
        self.fz.cfg = value

    @classmethod
    def load(cls, featurizer: FusionFeaturizer, path: str) -> FusionRanker:
        import lightgbm as lgb

        p = Path(path)
        booster = lgb.Booster(model_file=str(p / "model.txt"))
        meta = json.loads((p / "fusion.json").read_text())
        return cls(featurizer, booster, meta["features"])

    def rank(self, precursor_mz, adducts, spectra, modes, ces, instruments):
        cand = self.fz.candidates(precursor_mz, adducts, spectra, modes, ces, instruments)
        if not len(cand):
            out, info = self.fz.learned.rank(
                precursor_mz, adducts, spectra, modes, ces, instruments
            )
            return out, {**info, "fusion": False}
        score = self.booster.predict(cand[self.features].to_numpy(np.float32))
        if self.fz.cfg.prior_weight:
            score = with_prior(score, cand, self.fz.cfg.prior_weight)
        order = np.argsort(-score, kind="stable")
        if self.fz.cfg.diversity > 0:  # hedge the slots across distinct structures
            from casmi.candidates.slots import diversify

            idx = cand.index.to_numpy()
            fps = np.zeros((len(cand), self.fz.learned.fp.shape[1]), np.uint8)
            fps[idx >= 0] = np.asarray(self.fz.learned.fp[idx[idx >= 0]])
            for j in np.flatnonzero(idx < 0):  # generated candidates: fingerprint on the fly
                f = F.fingerprint(cand.smiles.iat[j])
                if f is not None:
                    fps[j] = f
            order = diversify(score, fps, self.fz.cfg.diversity, self.fz.cfg.n_out)
        out, seen = [], set()
        for i in order:
            k = chem.inchikey14(cand.smiles.iat[i])
            if k and k not in seen:
                seen.add(k)
                out.append(cand.smiles.iat[i])
                if len(out) >= self.fz.cfg.n_out:
                    break
        return out, {"n_candidates": len(cand), "fusion": True}


__all__ = [
    "ANALOG_FEATURES",
    "FEATURES",
    "FusionConfig",
    "FusionFeaturizer",
    "FusionRanker",
    "with_prior",
]

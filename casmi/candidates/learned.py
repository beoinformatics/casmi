"""Phase 4 ranker: baseline library hits first, then DB-window candidates by model score.

score(candidate) = mean over query spectra of cos(spec_emb, mol_emb) + prior_weight * prior
prior = w_coconut * in_coconut + w_pmid * log1p(n_pmid) + w_spectral * dep_spectral
      + w_np * dep_np + w_sid * log1p(n_sid) + w_syn * log1p(n_syn)
(defaults reproduce submissions 003/004: in_coconut + log1p(n_pmid) / 5; the dep_*/n_sid/n_syn
columns come from the DB's row-aligned cid_meta.parquet and count as 0 when absent).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from functools import lru_cache

from casmi import chem
from casmi.candidates.baseline import BaselineRanker, query_mass
from casmi.candidates.library import cosine_greedy
from casmi.models import featurize as F
from casmi.models.encoders import ContrastiveModel, EncoderConfig


@dataclass(frozen=True)
class LearnedConfig:
    ppm: float = 10.0
    tol: float = 0.01
    hit_threshold: float = 0.7
    lib_sim: str = "cosine"  # library similarity: cosine | entropy (28 Nov, entropy_eval.py)
    lib_agg: str = "mean"  # over query spectra: mean of best | max
    lib_shift: bool = False  # 7 Dec: adduct-shifted matching for other-adduct references
    prior_weight: float = 0.0
    # literature prior (27 Nov): + pmid_weight x z(log1p n_pmid) over the mass window, in units of
    # the window score's std; also reorders library hits (cosine + 0.25 x pmid_weight x z)
    pmid_weight: float = 0.0
    # popularity term (tier-2 channel, 4 Dec): + pop_weight x (log1p n_sid + log1p n_pmid) in units
    # of the window score's std, i.e. the order of z(score) + pop_weight x pop
    pop_weight: float = 0.0
    w_coconut: float = 1.0
    w_pmid: float = 0.2
    w_spectral: float = 0.0
    w_np: float = 0.0
    w_sid: float = 0.0
    w_syn: float = 0.0
    agg: str = "mean"  # per-spectrum similarity combination, see aggregate()
    max_peaks: int = 64
    score_mode: str = ""  # set model (setfp): emb | fz | sum; "" = the model's own setting
    n_out: int = 25
    # rerank of the top-K DB candidates (by score) with the forward model and the fragmenter:
    #   score += fwd_weight * fwd_cos + frag_weight * frag_share_w
    rerank_top_k: int = 30
    fwd_weight: float = 0.0
    frag_weight: float = 0.0
    rerank_max_spectra: int = 4
    # regime gate: the forward model is applied only when the query's adducts are in
    # rerank_adducts and the candidate has <= rerank_max_heavy heavy atoms (0 = no limit)
    rerank_max_heavy: int = 0
    rerank_adducts: tuple[str, ...] = ()
    # diversity-aware slot allocation of the DB window (casmi.candidates.slots; 0 = plain order)
    diversity: float = 0.0
    # substructure model (casmi.candidates.subform_scorer): score = model_weight * sim
    #   + subform_weight * z(window log-likelihood of the candidate's bits) + prior
    model_weight: float = 1.0
    subform_weight: float = 0.0
    # training-free physics rescore (casmi.physics, attach_physics): the top physics_top
    # candidates by model score get score += physics_weight * std(score) * z(physics), z and std
    # over those candidates (= the gated equal-weight z-sum "sim + cos_vAll" within a formula)
    physics_weight: float = 0.0
    physics_top: int = 64
    # second rescore term (e.g. the formula-word model next to Learned Physics), same top set
    # (chosen before either rescore), same z-sum rule; attached as LearnedRanker.physics2
    physics2_weight: float = 0.0
    # SheetNet (casmi.models.sheet_scorer) as a third rescore term, same top set and rule
    sheet_weight: float = 0.0
    # source-organism prior (10 Dec, scripts/build_organism_flags.py: COCONUT organisms mapped to
    # NCBI Taxonomy): within each formula group of the rescored top set, score += std(group) *
    # (org_plant_weight * plant + org_other_weight * other source), centred on the group mean so
    # the order between formulas is unchanged. 0 = off.
    org_plant_weight: float = 0.0
    org_other_weight: float = 0.0
    # analog vote (second engine, EXPERIMENTS 2026-11-26): score += vote_weight * std(score) *
    # z(vote) over the whole window, vote = sim^4-weighted mean Tanimoto of each candidate to the
    # query's library analogs (casmi.candidates.analog); attached as LearnedRanker.analog
    vote_weight: float = 0.0
    # cross-polarity term (28 Nov, scripts/xpol_window_eval2.py): negative query spectra vs the
    # candidate's POSITIVE library spectra, x = best of cosine and precursor-shifted cosine;
    # score += xpol_weight * std(score) * (x - xpol_center) / xpol_scale, 0 without positive
    # references (center / scale = median / sd of wrong candidates: having references earns 0)
    xpol_weight: float = 0.0
    xpol_center: float = 0.076
    xpol_scale: float = 0.186
    # learned library-trust ranker (29 Nov; casmi/candidates/trust.py): the final order of the
    # window comes from a LightGBM ranker over model scores + library evidence; library hits stay
    # in the window instead of taking the first slots. Hits outside the window (the ranker cannot
    # score them, e.g. structures outside the NP pool) keep 026r's rule: first slots, by score
    trust_hits_outside_at: int = 1
    # 7 Dec: when slot 1 is a library hit, the window's own leader takes slot 2 (hedge against
    # false hits: 27 % of np-h c2 molecules carry one, and the model had the answer first in a
    # third of them). Costs nothing when the hit is right.
    alternate: bool = False
    # 7 Dec: keep the hits-first rule under the analog ranker (029c dropped it; this isolates
    # the ranker's window order as the one change)
    arank_hits: bool = False
    # analog-derived candidates (casmi.candidates.generate, EXPERIMENTS 2026-11-26): products of
    # the query's library analogs under a known modification matching the mass difference join
    # the window (index < 0, fingerprint on the fly, no documentation); needs LearnedRanker.analog
    generate: bool = False
    gen_max_total: int = 200
    # > 0: generated candidates do not compete in the window; the best gen_block_n of them (by
    # score) are inserted as a block from this absolute list rank (public 0.509 tier geometry;
    # EXPERIMENTS 2026-11-26: mixed costs nplib c2 -0.08, block from rank 3 -0.02)
    gen_block_start: int = 0
    gen_block_n: int = 8
    # validation only (c2/c3, the held-out truths of mask_spectral_std): the truth's
    # documentation counts (n_pmid, n_sid, n_syn) are set to its window's median, so a famous
    # validation compound (np splits: ~220 public spectra each) looks like an average candidate
    # (user, 2026-11-24: the prior otherwise decides np-split validation, 0.81 vs LB ~0.10)
    doc_neutral: bool = False
    # two-level ranking (1 Dec, meta/plan_two_tier.md): each channel ranks its own candidates
    # (lib = library structures by similarity >= lib_floor, reordered within formula by
    # z(similarity) + lib_model_lam z(window score); db = DB candidates in the mass window by
    # the full score; dcut / lp / fw / vote = the same DB candidates by one ranker alone), the top k
    # of every channel are pooled and ordered by
    # sum_c weight_c / (rrf_k + rank_c). Replaces the library-hit rule. None = off.
    # {"weights": {"lib": 1.0, "db": 1.0}, "k": 40, "rrf_k": 3.0, "lib_floor": 0.5,
    #  "lib_model_lam": 1.0}
    channels: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _z(vals) -> list[float]:
    """z within a group over the finite members; missing / std 0 / < 2 values -> 0."""
    x = np.array([np.nan if v is None else float(v) for v in vals], float)
    ok = np.isfinite(x)
    if ok.sum() < 2 or not np.std(x[ok]) > 0:
        return [0.0] * len(x)
    z = (x - x[ok].mean()) / x[ok].std(ddof=1)
    return np.where(ok, z, 0.0).tolist()


def _formula(smi: str) -> str:
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else f"_bad:{smi}"


def combine_scores(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Equal-weight z-sum of two models' window scores, mapped back to a's mean and std."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return a
    s = (a - a.mean()) / a.std() + (b - b.mean()) / b.std()
    return a.mean() + a.std() * (s - s.mean()) / (s.std() + 1e-12)


def spectrum_floor_share(intensity) -> float:
    """Share of peaks at the spectrum's lowest intensity level (within 5 %): detector-floor
    peaks (single ion counts), common in negative-mode timsTOF spectra (27 Nov)."""
    it = np.asarray(intensity, float)
    if not len(it):
        return float("nan")
    return float(np.isclose(it, it.min(), rtol=0.05).mean())


def _ce_float(v) -> float:
    """Collision energy as one float (-1 unknown) from a scalar, list or array."""
    if v is None:
        return -1.0
    a = np.asarray(v, dtype=float).ravel()
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else -1.0


# cid_meta columns that encode "a public spectral library deposited this structure"
SPECTRAL_FLAGS = ("dep_spectral", "dep_mona", "dep_massbank", "dep_nist_ms")


def aggregate(sim: np.ndarray, spectra, agg: str) -> np.ndarray:
    """Combine per-spectrum candidate similarities ``sim`` (S, C) into one score per candidate.

    mean      plain average (003–005)
    max       the most confident spectrum decides
    npeaks    average weighted by each spectrum's peak count (information content)
    entropy   average weighted by each spectrum's intensity entropy (bits)
    lse       soft maximum: log-mean-exp with temperature 0.05, rewards agreement and confidence
    rrf       reciprocal-rank fusion over candidates, sum 1 / (60 + rank), scale-free
    """
    if sim.shape[0] == 1 or agg == "mean":
        return sim.mean(0)
    if agg == "max":
        return sim.max(0)
    if agg in ("npeaks", "entropy"):
        w = []
        for _mz, it in spectra:
            it = np.asarray(it, float)
            if agg == "npeaks":
                w.append(float(len(it)))
            else:
                p = it / it.sum() if it.sum() > 0 else np.ones(max(1, len(it))) / max(1, len(it))
                w.append(float(-(p * np.log2(p + 1e-12)).sum()))
        w = np.asarray(w) + 1e-6
        return (sim * (w / w.sum())[:, None]).sum(0)
    if agg == "lse":
        t = 0.05
        z = sim / t
        zmax = z.max(0)
        return t * (zmax + np.log(np.exp(z - zmax).mean(0)))
    if agg == "rrf":
        ranks = (-sim).argsort(1).argsort(1)  # 0 = best per spectrum
        f = (1.0 / (60.0 + ranks)).sum(0)
        m = sim.mean(0)  # put the fused score on the similarity scale so the prior term still fits
        return (f - f.mean()) / (f.std() + 1e-9) * (m.std() + 1e-9) + m.mean()
    raise ValueError(f"unknown agg {agg!r}")


def doc_prior(win: pd.DataFrame, cfg: LearnedConfig) -> np.ndarray:
    """Documentation prior per window row (see module docstring)."""

    def col(name):
        return win[name].to_numpy(float) if name in win else np.zeros(len(win))

    return (
        cfg.w_coconut * col("in_coconut")
        + cfg.w_pmid * np.log1p(col("n_pmid"))
        + cfg.w_spectral * col("dep_spectral")
        + cfg.w_np * col("dep_np")
        + cfg.w_sid * np.log1p(col("n_sid"))
        + cfg.w_syn * np.log1p(col("n_syn"))
    )


def load_model(path: str, device: str = "cpu") -> tuple[ContrastiveModel, dict]:
    p = Path(path)
    cfg = json.loads((p / "config.json").read_text())
    if cfg.get("model_type") == "dreams":
        from casmi.models.dreams import load_backbone
        from casmi.models.dreams_adapter import AdapterConfig, DreamsAdapterModel

        model = DreamsAdapterModel(AdapterConfig(**cfg["adapter"]))
        model.load_state_dict(torch.load(p / "model.pt", map_location=device))
        if not model.cfg.finetune_layers:  # fine-tuned: the backbone is in model.pt
            model.attach_backbone(load_backbone(model.cfg.dreams_ckpt).to(device))
        return model.to(device).eval(), cfg
    if cfg.get("model_type") == "peakatom":
        from casmi.models.merged import MergedConfig
        from casmi.models.peakatom import PeakAtomConfig, PeakAtomModel

        model = PeakAtomModel(MergedConfig(**cfg["merged"]), PeakAtomConfig(**cfg["peakatom"]))
        model.load_state_dict(torch.load(p / "model.pt", map_location=device))
        model.d2_dir = str(p)  # D2: bond_barriers.* shipped next to the checkpoint
        return model.to(device).eval(), cfg
    if cfg.get("model_type") == "merged":
        from casmi.models.merged import MergedConfig, MergedModel

        model = MergedModel(MergedConfig(**cfg["merged"]))
        if model.cfg.dreams:
            from casmi.models.dreams import load_backbone

            model.load_state_dict(torch.load(p / "model.pt", map_location=device))
            model.attach_backbone(load_backbone(model.cfg.dreams_ckpt).to(device))
            return model.to(device).eval(), cfg
    elif cfg.get("model_type") == "setfp":
        from casmi.models.setfp import SetConfig, SetModel

        model = SetModel(SetConfig(**cfg["set"]))
    else:
        model = ContrastiveModel(EncoderConfig(**cfg["encoder"]))
    model.load_state_dict(torch.load(p / "model.pt", map_location=device))
    return model.to(device).eval(), cfg


class LearnedRanker:
    def __init__(
        self,
        base: BaselineRanker,
        fp: np.ndarray,
        model: ContrastiveModel,
        cfg: LearnedConfig = LearnedConfig(),
        device: str = "cpu",
        fwd=None,
        frag=None,
    ):
        """``fwd``: casmi.models.cleavage.ForwardScorer (used when cfg.fwd_weight > 0);
        ``frag``: casmi.fragment.FragmentScorer (used when cfg.frag_weight > 0)."""
        self.base, self.fp, self.model, self.cfg = base, fp, model, cfg
        from dataclasses import replace as _replace

        core = getattr(model, "base", model)  # peak-fragment model wraps a merged model
        if hasattr(core, "score_mode") and cfg.score_mode:  # two-head models: scoring head
            core.score_mode = cfg.score_mode
        if hasattr(core, "encode_batch"):  # merged model: per-spectrum peaks before merging
            per = getattr(core.cfg, "per_spectrum_peaks", None) or core.cfg.n_peaks
            self.cfg = cfg = _replace(cfg, max_peaks=per)
        elif hasattr(core, "score_mode"):  # set model: its peak budget
            self.cfg = cfg = _replace(cfg, max_peaks=core.cfg.max_peaks)
        self.device = torch.device(device)
        self.fwd, self.frag = fwd, frag
        self.physics = None  # casmi.physics.PhysicsScorer (attach_physics)
        self.physics2 = None  # second rescore scorer (cfg physics2_weight)
        self.sheet = None  # SheetNet rescore scorer (cfg sheet_weight)
        self.analog = None  # AnalogIndex over this ranker's library layout (cfg vote_weight)
        # second scoring model (pipeline cfg "model2"): its window score is combined with the
        # first's by an equal-weight z-sum, rescaled to the first model's mean / std (so the
        # prior and physics weights keep their units); see combine_scores
        self.second = None
        # Dcut-family ensemble (pipeline cfg "model_ensemble", 27 Nov): extra first-stage models;
        # the first model's score becomes the mean window z-score over it and these, rescaled to
        # its own mean / std, before the second model's z-sum
        self.ensemble: list = []
        self.subform = None  # SubformScorer, used when cfg.subform_weight > 0
        self.diag = False  # True: rank() keeps the scored window in self.diag_win
        self.cache_mode = False  # True: score cache (all library cosines, hits kept in window)
        self.trust = None  # TrustRanker (cfg trust_ranker, set by the pipeline)
        self.arank = None  # AnalogRanker (cfg analog_ranker; needs self.analog), no hits rule
        self.spectrum_each = False  # True: also score each query spectrum alone (diag windows)
        self.cache_lib = None
        self.diag_win = None
        self.export_top = False  # rank(): info db_top_z / db_top_pop / db_top_ik14 (tier 2)
        self.dump_top = 0  # > 0: rank() puts the top rows (smiles, score, ik14) into info['top']

    def rerank(self, win: pd.DataFrame, spectra, precursor_mz, adducts, ces) -> pd.DataFrame:
        """Add forward-model / fragmenter evidence to the top-K rows of ``win`` (by score)."""
        cfg = self.cfg
        if (cfg.fwd_weight <= 0 or self.fwd is None) and (
            cfg.frag_weight <= 0 or self.frag is None
        ):
            return win
        k = cfg.rerank_max_spectra
        sp, pm, ad = spectra[:k], np.asarray(precursor_mz[:k], float), list(adducts[:k])
        ce = [_ce_float(v) for v in ces[:k]] if ces is not None else [-1.0] * len(sp)
        if cfg.rerank_adducts:
            keep = [i for i, a in enumerate(ad) if a in cfg.rerank_adducts]
            if not keep:
                return win
            sp, pm, ad, ce = (
                [sp[i] for i in keep],
                pm[keep],
                [ad[i] for i in keep],
                [ce[i] for i in keep],
            )
        top = win.nlargest(min(cfg.rerank_top_k, len(win)), "score")
        bonus = np.zeros(len(top))
        for i, smi in enumerate(top.smiles):
            if cfg.rerank_max_heavy:
                mol = Chem.MolFromSmiles(smi)
                if mol is None or mol.GetNumAtoms() > cfg.rerank_max_heavy:
                    continue
            if cfg.fwd_weight > 0 and self.fwd is not None:
                v = self.fwd.score(smi, sp, pm, ad, ce)
                bonus[i] += cfg.fwd_weight * (0.0 if np.isnan(v) else v)
            if cfg.frag_weight > 0 and self.frag is not None:
                v = self.frag.score(smi, sp, pm, ad, ces=ce)["share_w"]
                bonus[i] += cfg.frag_weight * (0.0 if np.isnan(v) else v)
        score = win.score.to_numpy(float).copy()
        score[win.index.get_indexer(top.index)] += bonus
        return win.assign(score=score)

    @torch.no_grad()
    def embed_spectra(self, spectra, precursor_mz, adducts, modes, ces, instruments, model=None):
        feats = [
            F.spectrum_features(mz, it, p, a, m, c, i, F.SpectrumFeatConfig(self.cfg.max_peaks))
            for (mz, it), p, a, m, c, i in zip(
                spectra, precursor_mz, adducts, modes, ces, instruments, strict=True
            )
        ]
        t = {
            k: torch.from_numpy(np.stack([f[k] for f in feats])).to(self.device)
            for k in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz")
        }
        t = {k: (v.long() if k in ("adduct", "mode", "instrument") else v) for k, v in t.items()}
        return (model or self.model).spec(
            t["peaks"],
            t["mask"],
            t["adduct"],
            t["mode"],
            t["instrument"],
            t["ce"],
            t["precursor_mz"],
        )

    @torch.no_grad()
    def model_scores(self, model, bits, win, spectra, precursor_mz, adducts, modes, ces, inst):
        """One model's window score: two-tower cosine (aggregated over spectra), then the
        peak-fragment cross-encoder when the model has one. -> (score, two-tower part)."""
        s = self.embed_spectra(spectra, precursor_mz, adducts, modes, ces, inst, model=model)
        mol = getattr(model, "score_cols", model.mol)(bits.to(self.device))
        per = (s @ mol.T).cpu().numpy()  # (spectra, candidates) two-tower similarities
        if model is self.model:
            self.last_tt = per
        sim = self.cfg.model_weight * aggregate(per, spectra, self.cfg.agg)
        sim_tt = sim
        if hasattr(model, "cross_rerank"):  # peak-fragment cross-encoder
            sim = model.cross_rerank(sim, win.smiles.to_numpy())
        return sim, sim_tt

    def organism_rescore(self, sim, smiles, top):
        """Within-formula source-organism bonus on the rescored top set (see LearnedConfig)."""
        from collections import defaultdict

        sim = np.asarray(sim, dtype=float).copy()
        groups = defaultdict(list)
        for i in top:
            groups[_formula(str(smiles[i]))].append(int(i))
        n_flag = 0
        for idx in groups.values():
            if len(idx) < 2:
                continue
            b = np.array([self.organism_bonus(str(smiles[i])) for i in idx])
            if not b.any():
                continue
            n_flag += int((b > 0).sum())
            s = sim[idx]
            sd = s.std() or 1.0
            sim[idx] = s + sd * (b - b.mean())
        self.last_org_flagged = n_flag
        return sim

    def organism_bonus(self, smiles: str) -> float:
        key = self._std_ik14(smiles)
        f = self.organism.get(key) if key else None
        if f is None:
            return 0.0
        return self.cfg.org_plant_weight if f == "plant" else self.cfg.org_other_weight

    @staticmethod
    @lru_cache(maxsize=500_000)
    def _std_ik14(smiles: str):
        m = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None

    def physics_rescore(
        self, sim, smiles, spectra, precursor_mz, adducts, ces, scorer=None, weight=None, top=None
    ):
        """Add the physics score to the top cfg.physics_top candidates (see LearnedConfig).
        ``scorer``/``weight`` default to self.physics / cfg.physics_weight; ``top`` (indices)
        fixes the rescored set, so a second term rescores the same candidates."""
        cfg = self.cfg
        scorer = self.physics if scorer is None else scorer
        weight = cfg.physics_weight if weight is None else weight
        sim = np.asarray(sim, dtype=float).copy()
        if top is None:
            top = np.argsort(-sim, kind="stable")[: cfg.physics_top]
        ces = list(ces) if ces is not None else [None] * len(spectra)
        specs = []
        for (mz, it), p, a, c in zip(spectra, precursor_mz, adducts, ces, strict=True):
            e = _ce_float(c)
            sign = 1.0 if str(a).endswith("+") else -1.0
            specs.append((mz, it, float(p), sign, e if e > 0 else np.nan))
        if getattr(scorer, "wants_adducts", False):  # adduct-aware Learned Physics (carrier head)
            scorer.adducts = [str(a) for a in adducts]
        ph, each = [], []
        if hasattr(scorer, "score_many"):  # group scorers (SheetNet): all top candidates at once
            ph = np.asarray(scorer.score_many(list(smiles[top]), specs), float)
            each = [np.full(len(specs), np.nan)] * len(ph)
        else:
            for smi in smiles[top]:
                ph.append(scorer.score(smi, specs))
                each.append(getattr(scorer, "last_each", np.full(len(specs), np.nan)))
            ph = np.array(ph)
        if self.diag:  # per-spectrum scores of the rescored rows (per-molecule combiner study)
            full = [None] * len(sim)
            for i, e in zip(top, each, strict=True):
                full[i] = np.asarray(e, float).round(5).tolist()
            self.last_each = full
        phys = np.full(len(sim), np.nan)
        phys[top] = ph
        ok = np.isfinite(ph)
        if ok.sum() > 1 and np.nanstd(ph) > 0:
            z = np.where(ok, (ph - np.nanmean(ph)) / np.nanstd(ph), 0.0)
            sim[top] = sim[top] + weight * sim[top].std() * z
        return sim, phys

    def query_analogs(self, spectra, precursor_mz, modes, mass):
        """The query's library analogs with a known structure -> (similarities, SMILES)."""
        base = self.base
        an = self.analog.analogs(spectra, precursor_mz, modes, mass, lib=base.lib)
        asmi = [base.smiles_of.get(k) for k in an.index]
        ok = [j for j, s in enumerate(asmi) if s]
        return an.iloc[ok], [asmi[j] for j in ok]

    def generated(self, win, an, asmi, mass, seen_ik):
        """Analog-derived candidates not already in the window or taken by library hits, as
        window rows (index -1, -2, ...; documentation columns 0)."""
        from casmi.candidates.generate import GenerateConfig, generate_candidates

        if not len(an):
            return win
        amass = [self.analog.mass_of_ik.get(k, np.nan) for k in an.index]
        gcfg = GenerateConfig(ppm=self.cfg.ppm, max_total=self.cfg.gen_max_total)
        gen = generate_candidates(asmi, an.to_numpy(), amass, mass, gcfg)
        if len(gen):
            gen = gen[~gen.ik14.isin(seen_ik | set(win.ik14)) & ~gen.smiles.isin(set(win.smiles))]
        if not len(gen):
            return win
        keep = ("ik14", "smiles", "formula", "mass")
        gen = gen[list(keep)].assign(**{c: 0 for c in win.columns if c not in keep})
        gen.index = -np.arange(1, len(gen) + 1)
        gen = gen[list(win.columns)].astype({c: win[c].dtype for c in win.columns})
        return pd.concat([win, gen]) if len(win) else gen

    def window_fp(self, win) -> np.ndarray:
        """Packed fingerprints of the window rows; generated rows (index < 0) on the fly."""
        idx = win.index.to_numpy()
        if (idx >= 0).all():
            return np.asarray(self.fp[idx])
        out = np.zeros((len(idx), self.fp.shape[1]), np.uint8)
        out[idx >= 0] = np.asarray(self.fp[idx[idx >= 0]])
        for j in np.flatnonzero(idx < 0):
            f = F.fingerprint(win.smiles.iat[j])
            if f is not None:
                out[j] = f
        return out

    def vote_rescore(self, sim, win, spectra, precursor_mz, modes, mass, an=None, asmi=None):
        """Analog vote z-sum over the whole window (see LearnedConfig.vote_weight)."""
        from casmi.candidates.analog import vote

        sim = np.asarray(sim, dtype=float).copy()
        if an is None:
            an, asmi = self.query_analogs(spectra, precursor_mz, modes, mass)
        if not len(an):
            return sim, np.zeros(len(sim))
        v = np.asarray(vote(win.smiles.tolist(), an, asmi, self.analog.cfg.power), float)
        if v.std() > 0 and sim.std() > 0:
            sim = sim + self.cfg.vote_weight * sim.std() * (v - v.mean()) / v.std()
        return sim, v

    def xpol_rescore(self, sim, win, spectra, precursor_mz, modes, mass):
        """Cross-polarity z-sum term (see LearnedConfig.xpol_weight) -> (sim, x per candidate)."""
        cfg, lib = self.cfg, self.base.lib
        x = np.full(len(win), np.nan)
        nq = [j for j, md in enumerate(modes) if md == "negative" and len(spectra[j][0])]
        st = self.__dict__.setdefault("xpol_stats", [0, 0, 0])  # molecules, active, candidates
        if not nq:
            return sim, x
        st[0] += 1
        rows = lib.window_rows(mass, cfg.ppm)
        rows = rows[lib.mode[rows] == "positive"]
        if not len(rows):
            return sim, x
        rik = lib.ik14_arr[rows]
        pos = {k: i for i, k in enumerate(win.ik14.to_numpy())}
        rng = np.random.default_rng(0)
        prec = lib.meta.precursor_mz.to_numpy()
        for k in set(rik) & set(pos):
            rr = rows[rik == k]
            if len(rr) > 32:
                rr = rng.choice(rr, 32, replace=False)
            best = 0.0
            for r in rr:
                rmz, rit = lib.spectrum(int(r))
                pr = prec[r] if np.isfinite(prec[r]) else lib.mass_arr[r] + 1.007276
                for j in nq:
                    qmz, qit = spectra[j]
                    best = max(best, cosine_greedy(qmz, qit, rmz, rit, cfg.tol),
                               cosine_greedy(qmz, qit, rmz + (precursor_mz[j] - pr), rit, cfg.tol))  # fmt: skip  # noqa: E501
            x[pos[k]] = best
        n_x = int(np.isfinite(x).sum())
        st[1] += n_x > 0
        st[2] += n_x
        u = np.where(np.isfinite(x), (x - cfg.xpol_center) / cfg.xpol_scale, 0.0)
        sd = float(np.std(sim))
        if sd > 0:
            sim = np.asarray(sim, float) + cfg.xpol_weight * sd * u
        return sim, x

    def trust_order(self, win, spectra, modes, adducts, hits, smiles):
        """Window order by the trust ranker; library hits outside the window are inserted from
        slot cfg.trust_hits_outside_at on (by library score)."""
        from casmi.candidates.library import entropy_similarity
        from casmi.candidates.trust import features, library_aggregates

        lib = self.base.lib
        inwin = set(win.ik14)
        rows = [(k, j, r, c) for k, j, r, c in (self.cache_lib or []) if k in inwin]
        pairs = pd.DataFrame(rows, columns=["ik14", "spec", "lib_row", "cos"])
        if len(pairs):
            pairs["ent"] = [entropy_similarity(*spectra[int(j)], *lib.spectrum(int(r)))
                            for j, r in zip(pairs.spec, pairs.lib_row, strict=True)]  # fmt: skip
            pairs["ref_adduct"] = lib.meta.adduct.to_numpy()[pairs.lib_row.to_numpy(int)]
        agg = library_aggregates(pairs, [str(a) for a in adducts])
        w = pd.DataFrame({"ik14": win.ik14.to_numpy(), "sim1": win._s1.to_numpy(float),
                          "sim2": win._s2.to_numpy(float), "final": win.score.to_numpy(float),
                          "phys": win._ph.to_numpy(float),
                          "fw": win._fw.to_numpy(float)})  # fmt: skip
        ts = self.trust.score(features(w, agg, [str(m) for m in modes]))
        order = np.argsort(-ts, kind="stable")
        out = list(win.smiles.to_numpy()[order])
        outside = [k for k in hits.index if k not in inwin and k in self.base.smiles_of]
        pos = max(self.cfg.trust_hits_outside_at - 1, 0)
        for i, k in enumerate(outside):
            out.insert(min(pos + i, len(out)), self.base.smiles_of[k])
        return np.array(out, dtype=object)

    def analog_order(self, win, an, asmi, modes):
        """Window order by the analog ranker (casmi/candidates/analog_rank.py); no hits rule."""
        from casmi.candidates.analog_rank import features, fingerprints, tanimoto_matrix

        if an is None:
            raise RuntimeError("analog ranker needs the analog index (cfg analog_vote)")
        T = tanimoto_matrix(fingerprints(win.smiles.tolist()), fingerprints(asmi))
        w = pd.DataFrame({"ik14": win.ik14.to_numpy(), "final": win.score.to_numpy(float),
                          "sim1": win._s1.to_numpy(float), "sim2": win._s2.to_numpy(float),
                          "phys": win._ph.to_numpy(float),
                          "fw": win._fw.to_numpy(float)})  # fmt: skip
        ts = self.arank.score(features(w, an.index.to_numpy(), an.to_numpy(float), T,
                                       [str(m) for m in modes]))  # fmt: skip
        return win.smiles.to_numpy()[np.argsort(-ts, kind="stable")]

    @torch.no_grad()
    def rank(self, precursor_mz, adducts, spectra, modes, ces, instruments):
        cfg, base = self.cfg, self.base
        m = query_mass(precursor_mz, adducts)
        self.cache_lib = [] if (self.cache_mode or self.trust is not None) else None
        scores = base.lib.score_structures(
            spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol, collect=self.cache_lib,
            sim=cfg.lib_sim, agg=cfg.lib_agg, query_adducts=[str(a) for a in adducts],
            query_prec=np.asarray(precursor_mz, float), shift=cfg.lib_shift,
        )
        hits = scores[scores >= cfg.hit_threshold]
        out, seen_ik, used_std = [], set(), set()
        info = {
            "mass": m,
            "n_hits": len(hits),
            "n_lib": len(scores),
            "best_cos": float(scores.iloc[0]) if len(scores) else float("nan"),
            "hit_src": "",
            # top library structures (metric IK14, mean best cosine): class detection diagnostics
            "lib_top": [(k, float(v)) for k, v in scores.head(3).items()],
            "n_window": 0,
            "top_score": float("nan"),
            "score_gap": float("nan"),
        }
        if len(hits):
            rows = base.lib.window_rows(m, cfg.ppm)
            src = base.lib.src[rows[base.lib.ik14_arr[rows] == hits.index[0]]]
            info["hit_src"] = ",".join(sorted(set(src.tolist())))

        def add(smi):
            k = chem.inchikey14(smi)
            if k and k not in seen_ik:
                seen_ik.add(k)
                out.append(smi)

        pm, pm0 = {}, 0.0
        if cfg.pmid_weight > 0:  # literature prior: z of log1p(PMID count) over the mass window
            w0 = base.db.query(m, ppm=cfg.ppm)
            if len(w0) and "n_pmid" in w0:
                lp = np.log1p(w0.n_pmid.to_numpy(float))
                mu, sd = float(lp.mean()), float(lp.std()) or 1.0
                pm, pm0 = dict(zip(w0.ik14, (lp - mu) / sd, strict=True)), -mu / sd
            if len(hits) > 1 and pm:
                zh = [max((pm.get(x, pm0) for x in base.std_of.get(k, [k])), default=pm0)
                      for k in hits.index]  # fmt: skip
                hits = pd.Series(hits.to_numpy(float) + 0.25 * cfg.pmid_weight * np.array(zh),
                                 index=hits.index).sort_values(ascending=False)  # fmt: skip
        two = cfg.channels
        no_rule = self.trust is not None or (self.arank is not None and not cfg.arank_hits)
        for k in hits.index if (not no_rule and not two) else []:
            if len(out) >= cfg.n_out:
                break
            add(base.smiles_of[k])
            used_std.update(base.std_of.get(k, []))
        if len(out) < cfg.n_out:
            win = base.db.query(m, ppm=cfg.ppm)
            # score cache: library-hit structures stay in the window (merge studied offline)
            keep_hits = (self.cache_mode or no_rule
                         or bool(two))  # fmt: skip
            drop = base.exclude_std if keep_hits else used_std | base.exclude_std
            win = win[~win.ik14.isin(drop)]
            if base.mask_spectral_std and SPECTRAL_FLAGS[0] in win:
                # validation c2/c3: the held-out structure has "no public spectra" by construction
                mk = win.ik14.isin(base.mask_spectral_std).to_numpy()
                win = win.assign(
                    **{c: np.where(mk, 0, win[c].to_numpy()) for c in SPECTRAL_FLAGS if c in win}
                )
                if cfg.doc_neutral and mk.any() and (~mk).any():
                    win = win.assign(
                        **{
                            c: np.where(mk, np.median(win[c].to_numpy(float)[~mk]), win[c])
                            for c in ("n_pmid", "n_sid", "n_syn")
                            if c in win
                        }
                    )
            an = asmi = None
            if self.analog is not None and (cfg.generate or cfg.vote_weight > 0
                                            or self.arank is not None):  # fmt: skip
                an, asmi = self.query_analogs(spectra, precursor_mz, modes, m)
            if cfg.generate and an is not None:
                win = self.generated(win, an, asmi, m, seen_ik)
            if len(win):
                wfp = self.window_fp(win)
                bits = torch.from_numpy(F.unpack(wfp))
                args = (bits, win, spectra, precursor_mz, adducts, modes, ces, instruments)
                sim, sim_tt = self.model_scores(self.model, *args)
                tt_keep = getattr(self, "last_tt", None)
                if self.ensemble and len(sim) > 1:
                    s0 = np.asarray(sim, float)
                    zs = [(s0 - s0.mean()) / (s0.std() or 1.0)]
                    for extra in self.ensemble:
                        se = np.asarray(self.model_scores(extra, *args)[0], float)
                        zs.append((se - se.mean()) / (se.std() or 1.0))
                    zm = np.mean(zs, axis=0)
                    sim = s0.mean() + s0.std() * (zm - zm.mean()) / (zm.std() + 1e-12)
                sim2 = None
                sim1 = np.asarray(sim, float)  # first model alone (rank-fusion diagnostics)
                # raw first-model score: comparable across windows (tier-2 margin rule, 6 Dec)
                info["win_max_raw"] = float(sim1.max())
                if self.second is not None:
                    sim2, _ = self.model_scores(self.second, *args)
                    sim = combine_scores(sim, sim2)
                each1 = each2 = None
                if self.spectrum_each and len(spectra) > 1:  # each spectrum alone (27 Nov)
                    each1, each2 = [], []
                    for j in range(len(spectra)):
                        one = (bits, win, spectra[j : j + 1], precursor_mz[j : j + 1],
                               adducts[j : j + 1], modes[j : j + 1],
                               ces[j : j + 1] if ces is not None else None,
                               None if instruments is None else instruments[j : j + 1])  # fmt: skip
                        each1.append(np.asarray(self.model_scores(self.model, *one)[0], float))
                        if self.second is not None:
                            s2j = self.model_scores(self.second, *one)[0]
                            each2.append(np.asarray(s2j, float))
                    each1 = np.stack(each1, 1).round(5).tolist()
                    each2 = np.stack(each2, 1).round(5).tolist() if each2 else None
                self.last_tt = tt_keep
                phys = np.full(len(sim), np.nan)
                fw = None
                top = np.argsort(-np.asarray(sim, float), kind="stable")[: cfg.physics_top]
                pargs = (win.smiles.to_numpy(), spectra, precursor_mz, adducts, ces)
                sim0 = np.asarray(sim, float)
                phys_each = fw_each = None
                if self.physics is not None and cfg.physics_weight > 0 and len(sim) > 1:
                    sim, phys = self.physics_rescore(sim, *pargs, top=top)
                    phys_each = getattr(self, "last_each", None)
                if self.physics2 is not None and cfg.physics2_weight > 0 and len(sim) > 1:
                    # z-sum with the pre-rescore std, as if both terms were added at once
                    s2, fw = self.physics_rescore(
                        sim0, *pargs, scorer=self.physics2, weight=cfg.physics2_weight, top=top
                    )
                    fw_each = getattr(self, "last_each", None)
                    sim = np.asarray(sim, float) + (s2 - sim0)
                sheet_v = None
                if self.sheet is not None and cfg.sheet_weight > 0 and len(sim) > 1:
                    s3, sheet_v = self.physics_rescore(
                        sim0, *pargs, scorer=self.sheet, weight=cfg.sheet_weight, top=top
                    )
                    sim = np.asarray(sim, float) + (s3 - sim0)
                if getattr(self, "organism", None) is not None and len(sim) > 1 and (
                    cfg.org_plant_weight > 0 or cfg.org_other_weight > 0
                ):
                    sim = self.organism_rescore(sim, win.smiles.to_numpy(), top)
                vote_v = None
                if self.analog is not None and cfg.vote_weight > 0 and len(sim) > 1:
                    sim, vote_v = self.vote_rescore(
                        sim, win, spectra, precursor_mz, modes, m, an, asmi
                    )
                xpol_v = None
                if cfg.xpol_weight > 0 and len(sim) > 1:
                    sim, xpol_v = self.xpol_rescore(sim, win, spectra, precursor_mz, modes, m)
                if self.diag and self.subform is None:  # model score alone (channel diagnostics)
                    self.diag_win = pd.DataFrame(
                        {
                            "ik14": win.ik14.to_numpy(),
                            "formula": win.formula.to_numpy(),
                            "sim": sim,
                            "sim_tt": sim_tt,  # two-tower part alone (ablation)
                            # peak-fragment score alone (NaN outside the reranked top rows)
                            "sim_pf": getattr(self.model, "last_cross", np.full(len(sim), np.nan)),
                            "prior": doc_prior(win, cfg),
                            "phys": phys,  # physics score (NaN outside the rescored top)
                            "gen": win.index.to_numpy() < 0,  # analog-derived candidate
                        }
                    )
                    self.diag_win["sim1"] = sim1  # first model's score alone
                    if sim2 is not None:
                        self.diag_win["sim2"] = sim2  # second model's score alone
                    if fw is not None:
                        self.diag_win["fw"] = fw  # second rescore term alone (NaN outside top)
                    if sheet_v is not None:
                        self.diag_win["sheet"] = sheet_v  # SheetNet term alone (NaN outside top)
                    # per-spectrum scores (lists, query spectrum order; None outside the top)
                    if phys_each is not None:
                        self.diag_win["phys_each"] = phys_each
                    if fw_each is not None:
                        self.diag_win["fw_each"] = fw_each
                    if each1 is not None:
                        self.diag_win["dcut_each"] = each1  # first model on each spectrum alone
                    if each2 is not None:
                        self.diag_win["dphys_each"] = each2
                    self.diag_win["tt_each"] = [r.round(5).tolist() for r in self.last_tt.T] \
                        if getattr(self, "last_tt", None) is not None else None
                    meta = {"modes": [str(x) for x in modes], "adducts": [str(x) for x in adducts],
                            "ces": [_ce_float(v) for v in ces] if ces is not None else None,
                            "n_peaks": [len(sp[0]) for sp in spectra],
                            "floor_share": [spectrum_floor_share(x[1]) for x in spectra],
                            }  # fmt: skip
                    self.diag_win["spec_meta"] = json.dumps(meta)
                    if vote_v is not None:
                        self.diag_win["vote"] = vote_v  # analog vote alone
                    if xpol_v is not None:
                        self.diag_win["xpol"] = xpol_v  # cross-polarity cosine alone
                    ce = [_ce_float(v) for v in ces] if ces is not None else None
                    for name, fs in (getattr(self, "diag_frag", None) or {}).items():
                        # explained-intensity share, depth-weighted (casmi/fragment.py share_w)
                        v = [
                            fs.score(smi, spectra, precursor_mz, adducts, ces=ce)["share_w"]
                            for smi in win.smiles
                        ]
                        self.diag_win[f"{name}_share_w"] = v
                if self.diag and self.subform is not None:
                    fpw = wfp
                    d = self.subform.score(
                        win.formula.to_numpy(),
                        fpw,
                        spectra,
                        precursor_mz,
                        adducts,
                        modes,
                        ces,
                        instruments,
                        all_scores=True,
                    )
                    self.diag_win = pd.DataFrame(
                        {
                            "ik14": win.ik14.to_numpy(),
                            "formula": win.formula.to_numpy(),
                            "sim": sim,
                            "prior": doc_prior(win, cfg),
                            "sf_ll": d["ll"],
                            "sf_cos": d["cos"],
                            "sf_tan": d["tan"],
                            "n_bits": np.unpackbits(fpw, axis=1).sum(1),
                        }
                    )
                if cfg.subform_weight > 0 and self.subform is not None:
                    ll = self.subform.score(
                        win.formula.to_numpy(),
                        wfp,
                        spectra,
                        precursor_mz,
                        adducts,
                        modes,
                        ces,
                        instruments,
                    )
                    if np.isfinite(ll).sum() > 1:
                        z = (ll - np.nanmean(ll)) / (np.nanstd(ll) + 1e-6)
                        sim = sim + cfg.subform_weight * np.nan_to_num(z, nan=-3.0)
                if cfg.pmid_weight > 0 and pm and len(sim) > 1:
                    zp = np.array([pm.get(k, pm0) for k in win.ik14])
                    sim = sim + cfg.pmid_weight * float(np.std(sim)) * zp
                pop = None
                if cfg.pop_weight > 0 or self.export_top:
                    nsid = win["n_sid"].to_numpy(float) if "n_sid" in win else np.zeros(len(win))
                    npm = win["n_pmid"].to_numpy(float) if "n_pmid" in win else np.zeros(len(win))
                    pop = np.log1p(np.nan_to_num(nsid)) + np.log1p(np.nan_to_num(npm))
                    if cfg.pop_weight > 0 and len(sim) > 1:
                        sim = sim + cfg.pop_weight * float(np.std(sim)) * pop
                win = win.assign(score=sim + cfg.prior_weight * doc_prior(win, cfg))
                if self.export_top and len(win):  # tier-2 promotion evidence
                    sc0 = win.score.to_numpy(float)
                    j = int(np.argmax(sc0))
                    sd = float(np.std(sc0)) if len(sc0) > 1 else 0.0
                    info["db_top_ik14"] = win.ik14.iloc[j]
                    info["db_top_z"] = float((sc0[j] - sc0.mean()) / sd) if sd > 0 else 0.0
                    info["db_top_pop"] = float(pop[j])
                    o10 = np.argsort(-sc0, kind="stable")[:10]
                    info["raw_of"] = {win.ik14.iloc[i]: float(sim1[i]) for i in o10}
                    info["smi_std"] = {win.smiles.iloc[i]: win.ik14.iloc[i] for i in o10}
                if two:  # single-ranker channels (NaN = not scored by that ranker)
                    nan = np.full(len(win), np.nan)
                    win = win.assign(
                        _c_dcut=sim1,
                        _c_lp=phys,
                        _c_fw=nan if fw is None else np.asarray(fw, float),
                        _c_vote=nan if vote_v is None else np.asarray(vote_v, float),
                    )
                if self.trust is not None or self.arank is not None:  # ranker features
                    nan = np.full(len(win), np.nan)
                    s2a = nan if sim2 is None else np.asarray(sim2, float)
                    fwa = nan if fw is None else np.asarray(fw, float)
                    win = win.assign(_s1=sim1, _s2=s2a, _ph=phys, _fw=fwa)
                win = self.rerank(win, spectra, precursor_mz, adducts, ces)
                win = win.sort_values("score", ascending=False, kind="stable")
                sc = win.score.to_numpy()
                if self.diag and self.diag_win is not None:  # final score + slots taken by hits
                    fin = dict(zip(win.ik14, win.score.astype(float), strict=True))
                    self.diag_win["final"] = self.diag_win.ik14.map(fin)
                    self.diag_win["n_lib_slots"] = len(out)
                info["n_window"] = len(win)
                info["top_score"] = float(sc[0])
                info["score_gap"] = float(sc[0] - sc[1]) if len(sc) > 1 else float("nan")
                sd_sc = float(sc.std()) if len(sc) > 1 else 0.0
                info["score_gap_z"] = float((sc[0] - sc[1]) / sd_sc) if sd_sc > 0 else float("nan")
                smiles = win.smiles.to_numpy()
                if two:
                    smiles = self.channel_fuse(win, scores, two, info)
                if self.trust is not None and len(win) > 1:
                    smiles = self.trust_order(win, spectra, modes, adducts, hits, smiles)
                if self.arank is not None and len(win) > 1:
                    smiles = self.analog_order(win, an, asmi, modes)
                if self.dump_top and not two:
                    top = win.head(self.dump_top)
                    info["top"] = list(
                        zip(top.smiles, top.score.astype(float), top.ik14, strict=True)
                    )
                    info["top_formula"] = top.formula.tolist()  # ICEBERG groups (pipeline)
                if cfg.diversity > 0:
                    from casmi.candidates.slots import diversify

                    fps = self.window_fp(win)  # win is re-sorted: not wfp's order
                    smiles = smiles[diversify(sc, fps, cfg.diversity, cfg.n_out - len(out))]
                if cfg.gen_block_start > 0:  # generated rows only as a block from that rank
                    isg = win.index.to_numpy() < 0
                    pos = max(cfg.gen_block_start - 1 - len(out), 0)
                    keep, gen = smiles[~isg], smiles[isg][: cfg.gen_block_n]
                    smiles = np.concatenate([keep[:pos], gen, keep[pos:]])
                if cfg.alternate and out and len(smiles) and len(out) < cfg.n_out:
                    # slot 1 is a library hit: the window leader takes slot 2 (cfg.alternate)
                    lead = next((s for s in smiles if chem.inchikey14(s) not in seen_ik), None)
                    if lead is not None:
                        seen_ik.add(chem.inchikey14(lead))
                        out.insert(1, lead)
                        info["alternate"] = 1
                for smi in smiles:
                    if len(out) >= cfg.n_out:
                        break
                    add(smi)
        if two and not out:  # empty window: the library channel alone
            for smi in self.channel_fuse(None, scores, two, info):
                if len(out) >= cfg.n_out:
                    break
                add(smi)
        return out, info

    def channel_fuse(self, win, lib_scores, two: dict, info: dict) -> np.ndarray:
        """Two-level ranking: per-channel top-k lists, pooled by weighted reciprocal-rank fusion.
        Window rows are keyed by their DB (standard) IK14; a library structure joins the window
        row of one of its standard IK14s, else stands alone. Returns SMILES in fused order;
        info["top"] / ["top_formula"] = the fused top (forward-model rerank input)."""
        base = self.base
        w = two.get("weights", {"lib": 1.0, "db": 1.0})
        kch, rk = int(two.get("k", 40)), float(two.get("rrf_k", 3.0))
        smi, form, wsc = {}, {}, {}
        ranks: dict[str, dict] = {}
        if win is not None and len(win):
            keys = win.ik14.to_numpy()
            smi.update(zip(keys, win.smiles, strict=True))
            form.update(zip(keys, win.formula, strict=True))
            wsc.update(zip(keys, win.score.astype(float), strict=True))
            for ch in w:
                if ch == "lib":
                    continue
                col = "score" if ch == "db" else f"_c_{ch}"
                if col not in win:
                    continue
                v = win[col].to_numpy(float)
                ok = np.flatnonzero(np.isfinite(v))
                o = ok[np.argsort(-v[ok], kind="stable")][:kch]
                ranks[ch] = {keys[i]: r for r, i in enumerate(o, 1)}
        if "lib" in w and lib_scores is not None and len(lib_scores):
            ls = lib_scores[lib_scores >= float(two.get("lib_floor", 0.5))].head(kch)
            lk, lsim = [], []
            for k, v in ls.items():
                key = next((x for x in base.std_of.get(k, [k]) if x in smi), None)
                if key is None:
                    s_ = base.smiles_of.get(k)
                    if s_ is None:
                        continue
                    key = f"lib:{k}"
                    smi[key] = s_
                    form[key] = _formula(s_)
                if key not in lk:
                    lk.append(key)
                    lsim.append(float(v))
            # the window's ranker applied inside the channel: same-formula groups reordered by
            # z(similarity) + lam z(window score), slot-preserving (public forward-rerank rule)
            lam = float(two.get("lib_model_lam", 1.0))
            order = list(range(len(lk)))
            if lam > 0:
                groups: dict[str, list] = {}
                for i, k in enumerate(lk):
                    groups.setdefault(form[k], []).append(i)
                for idx in groups.values():
                    if len(idx) < 2:
                        continue
                    f = _z([lsim[i] for i in idx])
                    m = _z([wsc.get(lk[i]) for i in idx])
                    fused = [a + lam * b for a, b in zip(f, m, strict=True)]
                    new = [idx[j] for j in sorted(range(len(idx)), key=lambda j: (-fused[j], j))]
                    for slot, src in zip(idx, new, strict=True):
                        order[slot] = src
            ranks["lib"] = {lk[i]: r for r, i in enumerate(order, 1)}
        fused: dict[str, float] = {}
        for ch, rr in ranks.items():
            for k, r in rr.items():
                fused[k] = fused.get(k, 0.0) + float(w[ch]) / (rk + r)
        keys = sorted(fused, key=lambda k: -fused[k])
        if keys:
            info["fuse_top_channels"] = ",".join(ch for ch in ranks if keys[0] in ranks[ch])
            info["fuse_top_score"] = fused[keys[0]]
        if self.dump_top:
            top = keys[: self.dump_top]
            info["top"] = [(smi[k], fused[k], k) for k in top]
            info["top_formula"] = [form[k] for k in top]
        return np.array([smi[k] for k in keys], dtype=object)


def ce_instrument_columns(
    train_path: str, cache: str = "artifacts/ce_inst_cache.parquet"
) -> tuple[np.ndarray, np.ndarray]:
    """Per train row: mean collision energy (eV, -1 unknown) and raw instrument string.
    Cached in ``cache`` (30 MB) so pods without train.parquet can run the learned ranker."""
    import pyarrow.parquet as pq

    cp = Path(cache)
    if cp.exists():
        c = pd.read_parquet(cp)
        return c.ce.to_numpy(np.float32), c.instrument.to_numpy()
    t = pq.read_table(train_path, columns=["collision_energy_ev", "instrument_type"]).to_pandas()
    ce = np.array(
        [
            np.nanmean(v) if v is not None and len(v) and np.isfinite(v).any() else -1.0
            for v in t.collision_energy_ev.to_numpy()
        ],
        np.float32,
    )
    inst = t.instrument_type.to_numpy()
    try:
        pd.DataFrame({"ce": ce, "instrument": inst}).to_parquet(cp, index=False)
    except OSError:
        pass
    return ce, inst


__all__ = [
    "LearnedConfig",
    "LearnedRanker",
    "doc_prior",
    "load_model",
    "ce_instrument_columns",
    "pd",
]

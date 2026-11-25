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

from casmi import chem
from casmi.candidates.baseline import BaselineRanker, query_mass
from casmi.models import featurize as F
from casmi.models.encoders import ContrastiveModel, EncoderConfig


@dataclass(frozen=True)
class LearnedConfig:
    ppm: float = 10.0
    tol: float = 0.01
    hit_threshold: float = 0.7
    prior_weight: float = 0.0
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
    # validation only (c2/c3, the held-out truths of mask_spectral_std): the truth's
    # documentation counts (n_pmid, n_sid, n_syn) are set to its window's median, so a famous
    # validation compound (np splits: ~220 public spectra each) looks like an average candidate
    # (user, 2026-11-24: the prior otherwise decides np-split validation, 0.81 vs LB ~0.10)
    doc_neutral: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def combine_scores(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Equal-weight z-sum of two models' window scores, mapped back to a's mean and std."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return a
    s = (a - a.mean()) / a.std() + (b - b.mean()) / b.std()
    return a.mean() + a.std() * (s - s.mean()) / (s.std() + 1e-12)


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
        # second scoring model (pipeline cfg "model2"): its window score is combined with the
        # first's by an equal-weight z-sum, rescaled to the first model's mean / std (so the
        # prior and physics weights keep their units); see combine_scores
        self.second = None
        self.subform = None  # SubformScorer, used when cfg.subform_weight > 0
        self.diag = False  # True: rank() keeps the scored window in self.diag_win
        self.diag_win = None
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
        sim = self.cfg.model_weight * aggregate((s @ mol.T).cpu().numpy(), spectra, self.cfg.agg)
        sim_tt = sim
        if hasattr(model, "cross_rerank"):  # peak-fragment cross-encoder
            sim = model.cross_rerank(sim, win.smiles.to_numpy())
        return sim, sim_tt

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
        ph = np.array([scorer.score(s, specs) for s in smiles[top]])
        phys = np.full(len(sim), np.nan)
        phys[top] = ph
        ok = np.isfinite(ph)
        if ok.sum() > 1 and np.nanstd(ph) > 0:
            z = np.where(ok, (ph - np.nanmean(ph)) / np.nanstd(ph), 0.0)
            sim[top] = sim[top] + weight * sim[top].std() * z
        return sim, phys

    @torch.no_grad()
    def rank(self, precursor_mz, adducts, spectra, modes, ces, instruments):
        cfg, base = self.cfg, self.base
        m = query_mass(precursor_mz, adducts)
        scores = base.lib.score_structures(spectra, modes, m, ppm=cfg.ppm, tol=cfg.tol)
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

        for k in hits.index:
            if len(out) >= cfg.n_out:
                break
            add(base.smiles_of[k])
            used_std.update(base.std_of.get(k, []))
        if len(out) < cfg.n_out:
            win = base.db.query(m, ppm=cfg.ppm)
            win = win[~win.ik14.isin(used_std | base.exclude_std)]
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
            if len(win):
                bits = torch.from_numpy(F.unpack(np.asarray(self.fp[win.index.to_numpy()])))
                args = (bits, win, spectra, precursor_mz, adducts, modes, ces, instruments)
                sim, sim_tt = self.model_scores(self.model, *args)
                sim2 = None
                if self.second is not None:
                    sim2, _ = self.model_scores(self.second, *args)
                    sim = combine_scores(sim, sim2)
                phys = np.full(len(sim), np.nan)
                top = np.argsort(-np.asarray(sim, float), kind="stable")[: cfg.physics_top]
                pargs = (win.smiles.to_numpy(), spectra, precursor_mz, adducts, ces)
                sim0 = np.asarray(sim, float)
                if self.physics is not None and cfg.physics_weight > 0 and len(sim) > 1:
                    sim, phys = self.physics_rescore(sim, *pargs, top=top)
                if self.physics2 is not None and cfg.physics2_weight > 0 and len(sim) > 1:
                    # z-sum with the pre-rescore std, as if both terms were added at once
                    s2, _ = self.physics_rescore(
                        sim0, *pargs, scorer=self.physics2, weight=cfg.physics2_weight, top=top
                    )
                    sim = np.asarray(sim, float) + (s2 - sim0)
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
                        }
                    )
                    if sim2 is not None:
                        self.diag_win["sim2"] = sim2  # second model's score alone
                    ce = [_ce_float(v) for v in ces] if ces is not None else None
                    for name, fs in (getattr(self, "diag_frag", None) or {}).items():
                        # explained-intensity share, depth-weighted (casmi/fragment.py share_w)
                        v = [
                            fs.score(smi, spectra, precursor_mz, adducts, ces=ce)["share_w"]
                            for smi in win.smiles
                        ]
                        self.diag_win[f"{name}_share_w"] = v
                if self.diag and self.subform is not None:
                    fpw = np.asarray(self.fp[win.index.to_numpy()])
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
                        np.asarray(self.fp[win.index.to_numpy()]),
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
                win = win.assign(score=sim + cfg.prior_weight * doc_prior(win, cfg))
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
                smiles = win.smiles.to_numpy()
                if self.dump_top:
                    top = win.head(self.dump_top)
                    info["top"] = list(
                        zip(top.smiles, top.score.astype(float), top.ik14, strict=True)
                    )
                    info["top_formula"] = top.formula.tolist()  # ICEBERG groups (pipeline)
                if cfg.diversity > 0:
                    from casmi.candidates.slots import diversify

                    fps = np.asarray(self.fp[win.index.to_numpy()])
                    smiles = smiles[diversify(sc, fps, cfg.diversity, cfg.n_out - len(out))]
                for smi in smiles:
                    if len(out) >= cfg.n_out:
                        break
                    add(smi)
        return out, info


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

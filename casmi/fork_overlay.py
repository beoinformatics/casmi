"""Our Learned Physics as a third forward-model scorer in the public 0.514 stack (probe 031a).

The forked notebook's last cell re-sorts same-formula groups of each final list by
z(list position) + 0.5 z(ICEBERG) + 0.5 z(GLACIER) (``gl_fuse.rerank_multi``). This module produces
the same kind of score dict, ``{molecule_id: {smiles: score | None}}``, from our hybrid Learned
Physics (the 028g / 029a configuration), so the cell can add it as one more term. Only members of
same-formula groups (>= 2 in the top 25) are scored. ``scripts/build_fork.py`` inlines this source
into the notebook, so the Kaggle code dataset does not need a new version.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# hybrid Learned Physics as in 028g / 029a (cfg learned_physics + learned_physics_adduct)
LP_FILES = {
    "model": "learned_physics_w256/model.pt",
    "adduct_model": "fragcurvecomb_adduct4c/model.pt",
    "barriers": "physics_v1/bond_barriers",
    "bond_table": "physics_v1/bond_table_x.parquet",
    "variants": "physics_v1/variants.json",
}
# artifacts/library/config.json (hash 7cd4feccc2): the preprocessing every model was trained with
PREPROCESS = {
    "min_rel_intensity": 0.001,
    "max_above_precursor_da": 2.0,
    "mz_min": 0.0,
    "top_n": 150,
    "transform": "sqrt",
    "normalize": "max",
}


def _formula(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else ""


def _ce_float(v) -> float:
    if v is None:
        return -1.0
    a = np.asarray(v, dtype=float).ravel()
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else -1.0


def load_scorer(models_dir: str | Path, max_heavy: int = 60):
    from casmi.learned_physics import LearnedPhysicsScorer

    d = Path(models_dir)
    return LearnedPhysicsScorer(
        str(d / LP_FILES["model"]),
        str(d / LP_FILES["barriers"]),
        str(d / LP_FILES["bond_table"]),
        variants=str(d / LP_FILES["variants"]),
        max_heavy=max_heavy,
        adduct_model=str(d / LP_FILES["adduct_model"]),
    )


def lp_scores(
    sub: pd.DataFrame,
    test: pd.DataFrame,
    scorer,
    budget_s: float,
    top_n: int = 25,
    log=print,
) -> dict[str, dict[str, float | None]]:
    """Learned Physics log-likelihood for every member of a same-formula group (>= 2 members in
    the first ``top_n``) of each submission list. Molecules are processed in submission order
    until ``budget_s`` runs out; the rest get no entry (the fusion then ignores the term)."""
    from casmi import io

    pcfg = io.PreprocessConfig(**PREPROCESS)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    by_mid = {str(k): g for k, g in test.groupby(test.molecule_id.astype(str))}
    out: dict[str, dict[str, float | None]] = {}
    t0, n_sc, n_fail = time.time(), 0, 0
    for mid, raw in zip(sub.molecule_id.astype(str), sub[col].astype(str), strict=True):
        if time.time() - t0 > budget_s:
            log(f"LP: budget {budget_s:.0f}s reached after {len(out)} molecules")
            break
        g = by_mid.get(mid)
        cands = [s for s in raw.split(";") if s][:top_n]
        fms = [_formula(s) for s in cands]
        cnt = Counter(f for f in fms if f)
        members = [s for s, f in zip(cands, fms, strict=True) if f and cnt[f] >= 2]
        if g is None or not members:
            continue
        try:
            spectra = io.preprocess_frame(g, pcfg)
            specs = []
            for (mz, it), p, a, c in zip(
                spectra, g.precursor_mz, g.adduct, g.collision_energy_ev, strict=True
            ):
                e = _ce_float(c)
                sign = 1.0 if str(a).endswith("+") else -1.0
                specs.append((mz, it, float(p), sign, e if e > 0 else np.nan))
            scorer.adducts = [str(a) for a in g.adduct]
            d = {}
            for s in members:
                v = scorer.score(s, specs)
                d[s] = float(v) if np.isfinite(v) else None
            out[mid] = d
            n_sc += sum(v is not None for v in d.values())
        except Exception as e:  # one molecule never stops the overlay
            n_fail += 1
            log(f"LP: {mid} failed ({type(e).__name__}: {e})")
    log(
        f"LP: {len(out)} molecules, {n_sc} candidates scored, {n_fail} failures, "
        f"{time.time() - t0:.0f}s"
    )
    return out


# ---- probe 038a (10 Dec): Tally (SheetNet, in-house) as the third scorer in the fusion ----------
def load_tally(model_path: str | Path, barriers: str | Path, device: str = ""):
    """Tally-L2 best (casmi.models.sheet_scorer.SheetScorer, sheets built on the fly)."""
    from casmi.models.sheet_scorer import SheetScorer

    return SheetScorer(str(model_path), "/nonexistent_sheets", device=device, barriers=str(barriers))


def tally_scores(
    sub: pd.DataFrame,
    test: pd.DataFrame,
    scorer,
    budget_s: float,
    top_n: int = 25,
    log=print,
) -> dict[str, dict[str, float | None]]:
    """Tally score (sum over the molecule's spectra) for every member of a same-formula group
    (>= 2 members in the first ``top_n``); lp_scores' signature and budget logic."""
    from casmi import io

    pcfg = io.PreprocessConfig(**PREPROCESS)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    by_mid = {str(k): g for k, g in test.groupby(test.molecule_id.astype(str))}
    out: dict[str, dict[str, float | None]] = {}
    t0, n_sc, n_fail = time.time(), 0, 0
    for mid, raw in zip(sub.molecule_id.astype(str), sub[col].astype(str), strict=True):
        if time.time() - t0 > budget_s:
            log(f"Tally: budget {budget_s:.0f}s reached after {len(out)} molecules")
            break
        g = by_mid.get(mid)
        cands = [s for s in raw.split(";") if s][:top_n]
        fms = [_formula(s) for s in cands]
        cnt = Counter(f for f in fms if f)
        members = [s for s, f in zip(cands, fms, strict=True) if f and cnt[f] >= 2]
        if g is None or not members:
            continue
        try:
            spectra = io.preprocess_frame(g, pcfg)
            specs = []
            for (mz, it), p, a, c in zip(
                spectra, g.precursor_mz, g.adduct, g.collision_energy_ev, strict=True
            ):
                e = _ce_float(c)
                sign = 1.0 if str(a).endswith("+") else -1.0
                specs.append((mz, it, float(p), sign, e if e > 0 else np.nan))
            scorer.adducts = [str(a) for a in g.adduct]
            v = scorer.score_many(members, specs)
            d = {s: (float(x) if np.isfinite(x) else None) for s, x in zip(members, v, strict=True)}
            out[mid] = d
            n_sc += sum(x is not None for x in d.values())
        except Exception as e:  # one molecule never stops the overlay
            n_fail += 1
            log(f"Tally: {mid} failed ({type(e).__name__}: {e})")
    log(
        f"Tally: {len(out)} molecules, {n_sc} candidates scored, {n_fail} failures, "
        f"{time.time() - t0:.0f}s"
    )
    return out


# ---- probe 038c (10 Dec): source-organism prior as one more score in the same-formula fusion ----
def organism_scores(sub: pd.DataFrame, flags_path: str | Path, plant: float = 1.0, other: float = 0.25,
                    top_n: int = 25, log=print) -> dict[str, dict[str, float]]:
    """{molecule_id: {smiles: plant | other | 0}} for every member of a same-formula group (>= 2 in
    the first ``top_n``); flags per standard InChIKey14 (scripts/build_organism_flags.py)."""
    from rdkit import Chem

    of = pd.read_parquet(flags_path)
    kind = dict(zip(of.ik14_std, np.where(of.has_plant, plant, other)))
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    out: dict[str, dict[str, float]] = {}
    n_flag = 0
    for mid, raw in zip(sub.molecule_id.astype(str), sub[col].astype(str), strict=True):
        cands = [s for s in raw.split(";") if s][:top_n]
        fms = [_formula(s) for s in cands]
        cnt = Counter(f for f in fms if f)
        members = [s for s, f in zip(cands, fms, strict=True) if f and cnt[f] >= 2]
        if not members:
            continue
        d = {}
        for s in members:
            m = Chem.MolFromSmiles(s)
            k = Chem.MolToInchiKey(m)[:14] if m is not None else None
            d[s] = float(kind.get(k, 0.0))
            n_flag += d[s] > 0
        out[mid] = d
    log(f"organism: {len(out)} molecules, {n_flag} flagged members")
    return out


# ---- probe 031b: Dcut-family ensemble (027e) re-ranks each final top 25 ------------------------
DCUT_MODELS = [
    "peakatom_Dcut",
    "peakatom_Dcut_d2",
    "peakatom_Dcut_d2att",
    "peakatom_Dcut_d2att_np8",
    "peakatom_Dcut_np8",
    "peakatom_Dcut_d2_np8",
]


def load_dcut(models_dir: str | Path, device: str = "cpu"):
    """The 027e first-stage ensemble as a LearnedRanker (no library, no DB: model_scores only)."""
    from casmi.candidates.learned import LearnedConfig, LearnedRanker, load_model

    d = Path(models_dir)
    nets = [load_model(str(d / m), device)[0] for m in DCUT_MODELS]
    r = LearnedRanker(None, None, nets[0], LearnedConfig(), device=device)
    r.ensemble = nets[1:]
    return r


def dcut_scores(
    sub: pd.DataFrame, test: pd.DataFrame, ranker, budget_s: float, top_n: int = 25, log=print
) -> dict[str, dict[str, float | None]]:
    """Mean z-score over the ensemble for every candidate of each list's first ``top_n``
    (as 027e's first stage, but on the final list instead of the mass window)."""
    import torch

    from casmi import io
    from casmi.models import featurize as F

    pcfg = io.PreprocessConfig(**PREPROCESS)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    by_mid = {str(k): g for k, g in test.groupby(test.molecule_id.astype(str))}
    out: dict[str, dict[str, float | None]] = {}
    t0, n_fail = time.time(), 0
    for mid, raw in zip(sub.molecule_id.astype(str), sub[col].astype(str), strict=True):
        if time.time() - t0 > budget_s:
            log(f"Dcut: budget {budget_s:.0f}s reached after {len(out)} molecules")
            break
        g = by_mid.get(mid)
        cands = [s for s in raw.split(";") if s][:top_n]
        if g is None or len(cands) < 2:
            continue
        try:
            fps = [F.fingerprint(s) for s in cands]
            ok = [i for i, f in enumerate(fps) if f is not None]
            if len(ok) < 2:
                continue
            win = pd.DataFrame({"smiles": [cands[i] for i in ok]})
            bits = torch.from_numpy(F.unpack(np.stack([fps[i] for i in ok])))
            spectra = io.preprocess_frame(g, pcfg)
            args = (bits, win, spectra, g.precursor_mz.to_numpy(), g.adduct.tolist(),
                    g.ionization_mode.to_numpy(), g.collision_energy_ev.tolist(),
                    g.instrument_type.tolist())  # fmt: skip
            zs = []
            for net in [ranker.model, *ranker.ensemble]:
                s = np.asarray(ranker.model_scores(net, *args)[0], float)
                zs.append((s - s.mean()) / (s.std() or 1.0))
            zm = np.mean(zs, axis=0)
            d: dict[str, float | None] = {s: None for s in cands}
            d.update({cands[i]: float(v) for i, v in zip(ok, zm, strict=True)})
            out[mid] = d
        except Exception as e:  # one molecule never stops the overlay
            n_fail += 1
            log(f"Dcut: {mid} failed ({type(e).__name__}: {e})")
    log(f"Dcut: {len(out)} molecules, {n_fail} failures, {time.time() - t0:.0f}s")
    return out


def rrf_order(cands: list[str], scores: dict, lam: float, k: float = 3.0) -> list[str]:
    """Order by 1 / (k + position) + lam / (k + Dcut rank); unscored candidates get no Dcut term.
    Ties keep the original order."""
    sc = [(s, scores.get(s)) for s in cands]
    ranked = sorted((v, -i) for i, (_, v) in enumerate(sc) if v is not None)[::-1]
    drank = {-i: r for r, (_, i) in enumerate(ranked)}
    fused = [1.0 / (k + i) + (lam / (k + drank[i]) if i in drank else 0.0)
             for i in range(len(cands))]  # fmt: skip
    order = sorted(range(len(cands)), key=lambda i: (-fused[i], i))
    return [cands[i] for i in order]


# ---- probe 031d: Dcut as a candidate channel before the ICEBERG + GLACIER fusion -------------
# Stage 1 (here): for the leading formulas of each public list, the Dcut ensemble scores every
# candidate-DB isomer together with the list's own members of that formula; isomers Dcut puts in
# its top `dcut_top` that the list lacks are inserted right after the group's first member (list
# length unchanged, tail drops). Stage 2 (the public fusion cell, unchanged): z(position) +
# 0.5 z(ICEBERG) + 0.5 z(GLACIER) re-sorts each same-formula group, now including Dcut's picks.
COVERED = ("[M+H]+", "[M+Na]+")  # spectra the public ICEBERG / GLACIER step scores


def _formula_mass(smi: str) -> tuple[str, float] | None:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(smi)
    return None if m is None else (CalcMolFormula(m), float(ExactMolWt(m)))


def load_db(art_dir: str | Path):
    """Candidate DB (2.84M documented structures) + its packed Morgan fingerprints (memmap)."""
    from casmi.candidates.db import CandidateDB

    d = Path(art_dir) / "db"
    db = CandidateDB(str(d / "candidates.parquet"), meta=None)
    fp = np.load(d / "fp_morgan2_2048.npy", mmap_mode="r")
    return db, fp


def dcut_channel(
    sub: pd.DataFrame,
    test: pd.DataFrame,
    ranker,
    db,
    fp,
    budget_s: float,
    n_formulas: int = 3,
    top_scan: int = 10,
    dcut_top: int = 3,
    per_formula: int = 2,
    max_insert: int = 4,
    top_n: int = 25,
    max_isomers: int = 3000,
    insert_at: str = "first",
    log=print,
) -> tuple[dict[str, list[str]], dict]:
    """New lists {molecule_id: [smiles]} for molecules where Dcut inserted isomers, plus stats.
    Only molecules with a spectrum the fusion step covers ([M+H]+ / [M+Na]+, positive) are
    touched: elsewhere no forward model would judge the inserted candidates.
    ``insert_at``: "first" puts the picks right after the group's first member (031d); "last"
    after its last member inside the top_n, clamped so the picks stay inside the top_n (031e):
    they start from a weak position score and move up only if ICEBERG + GLACIER prefer them."""
    import torch

    from casmi import io
    from casmi.chem import inchikey14
    from casmi.models import featurize as F

    pcfg = io.PreprocessConfig(**PREPROCESS)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    by_mid = {str(k): g for k, g in test.groupby(test.molecule_id.astype(str))}
    nets = [ranker.model, *ranker.ensemble]
    new: dict[str, list[str]] = {}
    st = Counter()
    t0 = time.time()
    for mid, raw in zip(sub.molecule_id.astype(str), sub[col].astype(str), strict=True):
        if time.time() - t0 > budget_s:
            log(f"Dcut channel: budget {budget_s:.0f}s reached after {st['seen']} molecules")
            break
        st["seen"] += 1
        g = by_mid.get(mid)
        lst = [s for s in raw.split(";") if s]
        if g is None or len(lst) < 1:
            continue
        cov = (g.ionization_mode.astype(str).str.lower().str.startswith("pos")) & g.adduct.isin(
            COVERED
        )
        if not cov.any():
            st["uncovered"] += 1
            continue
        try:
            top = lst[:top_n]
            fm = [_formula_mass(s) for s in top]
            iks = [inchikey14(s) for s in top]
            forms: list[tuple[str, float]] = []
            for x in fm[:top_scan]:
                if x is not None and x[0] not in [f for f, _ in forms]:
                    forms.append(x)
                if len(forms) >= n_formulas:
                    break
            spectra = io.preprocess_frame(g, pcfg)
            args = (spectra, g.precursor_mz.to_numpy(), g.adduct.tolist(),
                    g.ionization_mode.to_numpy(), g.collision_energy_ev.tolist(),
                    g.instrument_type.tolist())  # fmt: skip
            inserts: list[tuple[int, list[str]]] = []  # (after position, smiles)
            for f, mass in forms:
                rows = db.query(mass, ppm=2.0)
                rows = rows[rows.formula == f]
                own = [i for i, x in enumerate(fm) if x is not None and x[0] == f]
                have = {iks[i] for i in own if iks[i]}
                rows = rows[~rows.ik14.isin(have)].head(max_isomers)
                if not len(rows):
                    continue
                own_fp = [F.fingerprint(top[i]) for i in own]
                own_ok = [i for i, x in zip(own, own_fp, strict=True) if x is not None]
                own_packed = [x for x in own_fp if x is not None]
                packed = np.asarray(fp[rows.index.to_numpy()])
                if own_packed:
                    packed = np.concatenate([np.stack(own_packed), packed])
                win = pd.DataFrame({"smiles": [top[i] for i in own_ok] + rows.smiles.tolist()})
                bits = torch.from_numpy(F.unpack(packed))
                zs = []
                for net in nets:
                    s = np.asarray(ranker.model_scores(net, bits, win, *args)[0], float)
                    zs.append((s - s.mean()) / (s.std() or 1.0))
                zm = np.mean(zs, axis=0)
                order = np.argsort(-zm, kind="stable")[:dcut_top]
                picks = [win.smiles.iat[j] for j in order if j >= len(own_ok)][:per_formula]
                st["scored"] += len(win)
                if picks:
                    if insert_at == "last":
                        pos = min(own[-1], top_n - 1 - min(len(picks), per_formula))
                    else:
                        pos = own[0]
                    inserts.append((pos, picks))
            if not inserts:
                continue
            capped, n_ins = [], 0
            for pos, picks in inserts:  # leading formulas first get the insert budget
                picks = picks[: max(0, max_insert - n_ins)]
                capped.append((pos, picks))
                n_ins += len(picks)
            out = list(lst)
            for pos, picks in sorted(capped, key=lambda t: -t[0]):  # back to front: stable pos
                out[pos + 1 : pos + 1] = picks
            new[mid] = out[: len(lst)]
            st["changed"] += 1
            st["inserted"] += n_ins
        except Exception as e:  # one molecule never stops the overlay
            st["failed"] += 1
            log(f"Dcut channel: {mid} failed ({type(e).__name__}: {e})")
    st["seconds"] = int(time.time() - t0)
    log(f"Dcut channel: {dict(st)}")
    return new, dict(st)

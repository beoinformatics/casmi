"""Within-formula gate for synthetic spectra from Learned Physics (the curve + comb model,
casmi.models.fragapp.CurveCombAppearance; scripts/viz_physics_failures.curve_spectrum) against
Simple Physics
(bond weights, submissions 022-024): column base = Simple Physics, curve = Learned Physics.

Per candidate (high-resolution query spectra only; queries with candidates > --max-heavy heavy
atoms skipped): mean cosine and mean Spearman rank correlation (every mass where either side has
something, 0 on the other) of its synthetic spectrum vs the query spectrum, for base (today's
physics) and curve; and the cosine between its synthetic spectrum and the TRUE structure's
(isomer separation: real isomer spectra median ~0.1-0.24).

  python scripts/curve_gate.py --model artifacts/models/X/model.pt --workers 3
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

sys.path.insert(0, str(Path(__file__).parent))
from spectrum_rankcorr import rankcorr  # noqa: E402

from casmi.bondtable import energy_per_dof  # noqa: E402
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.io import low_precision  # noqa: E402
from casmi.learned_physics import curve_spectrum  # noqa: E402
from casmi.models.fragapp import load_curve_net  # noqa: E402
from casmi.physics import LOW, PhysicsScorer, cosine  # noqa: E402
from casmi.similarity import aligned, entropy_similarity, log_likelihood  # noqa: E402

_SC = _Q = _NET = _TRUTH = None
_KEEP_PAIRS = ""  # --keep-pairs DIR: each candidate's aligned peak pairs, one file per query
_INST: dict = {}  # qid -> instrument family per query spectrum (build_query_instruments.py)


def init(phys, queries, model, truths, comb_prior="", instruments="", keep_pairs=""):
    global _SC, _Q, _NET, _TRUTH, _KEEP_PAIRS
    _KEEP_PAIRS = keep_pairs
    torch.set_num_threads(1)
    _SC = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=4,
    )
    with open(queries, "rb") as f:
        _Q = pickle.load(f)
    _NET = load_curve_net(model)
    global _INST
    _INST = pickle.load(open(instruments, "rb")) if instruments else {}
    if comb_prior:  # ablation: one fixed H-shift pattern instead of the comb head
        import json

        import casmi.learned_physics as lp

        lp.COMB_PRIOR = json.load(open(comb_prior))["share"]
    _TRUTH = truths


# quick kernel test (user, 2026-11-23): fixed alternatives to the likelihood, on the same
# aligned peak pairs (ob = observed, pr = predicted; zeros where only one side has a peak)
K4_M = np.array(  # rows: observed level, cols: predicted level (absent, <1 %, 1-10 %, >10 %)
    [[0.0, 0.0, -0.5, -1.0], [0.0, 0.1, 0.1, 0.0], [-0.5, 0.2, 0.5, 0.5], [-1.0, 0.2, 0.7, 1.0]]
)


def _shares(x):
    return x / x.sum() if x.sum() > 0 else np.zeros_like(x)


def _qrank(x):
    """within-spectrum quantile rank of each peak: 0 absent, 1 the base peak"""
    r = np.zeros(len(x))
    k = x > 0
    if k.any():
        o = np.argsort(np.argsort(x[k]))
        r[k] = (o + 1) / k.sum()
    return r


def _level(x):
    return np.digitize(x, [1e-12, 0.01, 0.10])


def kernels(ob, pr) -> dict:
    if ob.sum() <= 0:
        return {f"k{i}": np.nan for i in range(1, 5)}
    q, p = _shares(ob), _shares(pr)
    q1 = np.where(q >= 0.01, q, 0.0)
    k1 = float((_shares(q1) * np.log(np.maximum(p, 1e-3))).sum())
    k2 = float((q * np.log(np.maximum(p, 1e-3))).sum() + (p * np.log(np.maximum(q, 1e-3))).sum())
    k3 = float((_qrank(q) * _qrank(p)).sum() / max(len(q), 1))
    k4 = float(K4_M[_level(q), _level(p)].sum())
    return {"k1": k1, "k2": k2, "k3": k3, "k4": k4}


def binned(z, v, prec):
    k = (z >= LOW) & (z < prec - 0.5)
    u, inv = np.unique(np.round(z[k], 2), return_inverse=True)
    return dict(zip(u, np.bincount(inv, weights=v[k]), strict=True))


def syn_cos(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    x = np.array([np.sqrt(a.get(k, 0.0)) for k in keys])
    y = np.array([np.sqrt(b.get(k, 0.0)) for k in keys])
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def one_query(job):
    qid, max_heavy = job
    spectra, cands = _Q[qid]
    insts = _INST.get(qid) or [None] * len(spectra)  # aligned with the cache's spectrum order
    keep_ = [i for i, s in enumerate(spectra) if len(s[0]) and not low_precision(s[0])]
    spectra, insts = [spectra[i] for i in keep_], [insts[i] for i in keep_]
    if not spectra or any(
        (m := Chem.MolFromSmiles(s)) is not None and m.GetNumAtoms() > max_heavy for _, s in cands
    ):
        return [{"qid": qid, "ik14": ik, "skipped": True} for ik, _ in cands]
    synth = {}  # (candidate, kind) -> binned synthetic spectrum of the first spectrum
    mw = Descriptors.ExactMolWt(Chem.MolFromSmiles(cands[0][1]))  # same formula for all
    rows = []
    all_pairs: dict = {}  # ik14 -> list over spectra of (2, n) arrays (obs, pred)
    for ik, smi in cands:
        row = {"qid": qid, "ik14": ik, "skipped": False}
        t = _SC.table(smi)
        if t is None:
            rows.append(row)
            continue
        acc: dict[str, list] = {}
        pairs: list = []
        for si, (mz, it, prec, sign, ce) in enumerate(spectra):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            x = energy_per_dof(ce, prec, t.n_all)
            w = _SC.weights(t, smi, x, sign, ce)
            for kind, (z, v) in (
                ("base", _SC.variants.sticks(t, sign, w, prec)),
                (
                    "curve",
                    curve_spectrum(
                        _NET, smi, t, sign, prec, x, adduct_from_mass(prec, mw), insts[si]
                    ),
                ),
            ):
                acc.setdefault(kind, []).append(cosine(mz, it, z, v, prec))
                acc.setdefault(f"{kind}_rho", []).append(rankcorr(mz, it, z, v, prec))
                ob, pr = aligned(mz, it, z, v, prec)
                acc.setdefault(f"{kind}_ent", []).append(entropy_similarity(ob, pr))
                acc.setdefault(f"{kind}_ll", []).append(log_likelihood(ob, pr))
                if kind == "curve":
                    for kk, vv in kernels(ob, pr).items():
                        acc.setdefault(kk, []).append(vv)
                    if _KEEP_PAIRS:  # aligned peak pairs, for offline kernel tests
                        # every observed peak; predicted-only peaks from share 1e-4 up, the
                        # rest merged into one entry (keeps the files ~20x smaller)
                        ps = pr / pr.sum() if pr.sum() > 0 else pr
                        k = (ob > 0) | (ps >= 1e-4)
                        o_, p_ = np.append(ob[k], 0.0), np.append(pr[k], pr[~k].sum())
                        pairs.append(np.stack([o_, p_]).astype(np.float32))
                if si == 0:
                    synth[(ik, kind)] = binned(z, v, prec)
        row |= {k: float(np.nanmean(v)) for k, v in acc.items()}
        # per spectrum, for hybrid scoring (a different model per adduct class)
        if _KEEP_PAIRS:
            all_pairs[ik] = pairs
        row["curve_ll_s"] = [float(v) for v in acc.get("curve_ll", [])]
        row["base_ll_s"] = [float(v) for v in acc.get("base_ll", [])]
        row["adduct_s"] = [adduct_from_mass(s[2], mw) or "" for s in spectra]
        rows.append(row)
    if _KEEP_PAIRS:
        with open(Path(_KEEP_PAIRS) / f"{qid}.pkl", "wb") as f:
            pickle.dump(
                {
                    "spectra_ce": [s[4] for s in spectra],
                    "adducts": [adduct_from_mass(s[2], mw) for s in spectra],
                    "pairs": all_pairs,
                },
                f,
            )
    truth = _TRUTH.get(qid)
    for row in rows:
        for kind in ("base", "curve"):
            a, b = synth.get((row["ik14"], kind)), synth.get((truth, kind))
            row[f"{kind}_sim_truth"] = syn_cos(a, b) if a and b else np.nan
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--instruments", default="artifacts/cmp/count_query_instruments.pkl")
    ap.add_argument(
        "--comb-prior",
        default="",
        help="ablation: json with the constant H-shift pattern used instead of the comb head",
    )
    ap.add_argument(
        "--keep-pairs",
        default="",
        help="directory: store each candidate's aligned peak pairs (obs, pred) per spectrum",
    )
    ap.add_argument("--out", default="artifacts/cmp/curve_gate.parquet")
    a = ap.parse_args()
    if a.keep_pairs:
        Path(a.keep_pairs).mkdir(parents=True, exist_ok=True)
    w = pd.read_parquet(a.scores, columns=["qid", "ik14", "is_answer"])
    truths = w[w.is_answer].groupby("qid").ik14.first().to_dict()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(
        a.workers,
        initializer=init,
        initargs=(a.phys, a.queries, a.model, truths, a.comb_prior, a.instruments, a.keep_pairs),
    ) as p:
        for n, res in enumerate(p.imap_unordered(one_query, [(q, a.max_heavy) for q in todo]), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(a.out)
    print(f"done: {len(d)} candidates, {time.time() - t0:.0f} s")
    s = d[~d.skipped.astype(bool)].merge(w, on=["qid", "ik14"])
    print("\nper candidate, median over queries (truth vs other candidates):")
    for col in (
        "base",
        "curve",
        "base_ent",
        "curve_ent",
        "base_ll",
        "curve_ll",
        "base_rho",
        "curve_rho",
        "base_sim_truth",
        "curve_sim_truth",
    ):
        tr = s[s.is_answer][col].median()
        de = s[~s.is_answer][col].median()
        print(f"  {col:16s} truth {tr:.3f}   decoys {de:.3f}")


if __name__ == "__main__":
    main()

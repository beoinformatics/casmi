"""Per-spectrum rank correlation (Spearman) between the synthetic spectrum of a candidate and
the observed spectrum, over every mass where either has something (user, 2026-11-21: 0 for the
side that has nothing; 1.0 = every peak ordered like reality).

Masses: synthetic sticks merged into 0.01 Da bins; each observed peak (in range) takes the
synthetic weight within tolerance, synthetic bins with no observed peak get observed 0, observed
peaks with no synthetic weight get synthetic 0. Synthetic spectra:
  equal        every enumerated fragment, weight 1, flat H shifts
  bond         today's physics (bond-breakage weights, counted H shifts)
  bond_comb    bond weights, comb GNN (peakprofile_gnn1) for every fragment
  app_comb     appearance GNN (fragapp_groups) weights, comb GNN
For the true structure and the strongest decoy (today's cosine) of every gate query
(<= --max-heavy heavy atoms).

  python scripts/spectrum_rankcorr.py --workers 3
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import fragapp_gate as fg  # noqa: E402 (scripts/ on path)
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import spearmanr

from casmi.bondtable import energy_per_dof
from casmi.physics import DA, LOW, PPM, PhysicsScorer

_P = None


def init(phys, queries, model, profile):
    global _P
    fg.init(phys, queries, model)
    _P = PhysicsScorer(
        f"{phys}/bond_barriers",
        bond_table=f"{phys}/bond_table_x.parquet",
        variants=f"{phys}/variants.json",
        cache_size=4,
        profile=profile,
        profile_all=True,
    )


def rankcorr(mz, it, smz, swt, prec) -> float:
    k = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[k], swt[k]
    ok = (mz >= LOW) & (mz < prec - 0.5)
    mz, it = mz[ok], it[ok]
    if len(smz):
        u, inv = np.unique(np.round(smz, 2), return_inverse=True)
        bw = np.bincount(inv, weights=swt)
    else:
        u, bw = np.zeros(0), np.zeros(0)
    obs_v, pred_v = [], []
    used = np.zeros(len(u), bool)
    for m_, v in zip(mz, it**2, strict=True):
        tol = max(m_ * PPM * 1e-6, DA) + 0.005
        j = np.flatnonzero(np.abs(u - m_) <= tol)
        obs_v.append(v)
        pred_v.append(bw[j].sum() if len(j) else 0.0)
        used[j] = True
    obs_v += [0.0] * int((~used).sum())
    pred_v += list(bw[~used])
    if len(obs_v) < 3 or np.std(obs_v) == 0 or np.std(pred_v) == 0:
        return np.nan
    return float(spearmanr(obs_v, pred_v).statistic)


def one_query(job):
    (qid, truth), max_heavy, decoy = job
    spectra, cands = fg._Q[qid]
    smi = dict(cands)
    if any(
        (m := Chem.MolFromSmiles(s)) is not None and m.GetNumAtoms() > max_heavy for _, s in cands
    ):
        return []
    rows = []
    for role, ik in (("truth", truth), ("top decoy", decoy)):
        if ik is None:
            continue
        t = _P.table(smi[ik])
        ff = fg.fragment_features(smi[ik], t) if t is not None else None
        if ff is None:
            continue
        feats, frac = ff
        for si, (mz, it, prec, sign, ce) in enumerate(spectra):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if (mz < prec - 0.5).sum() < 3:
                continue
            x = energy_per_dof(ce, prec, t.n_all)
            wb = _P.weights(t, smi[ik], x, sign, ce)
            wa = fg.appearance(feats, frac, t.depth, sign > 0, x)
            hc = _P.shift_shares(t, smi[ik], None, sign, prec, mz, x)
            flat = np.full((len(t.mass), 7), 1 / 7)
            v = _P.variants
            row = {"qid": qid, "role": role, "spec": si, "ce_known": bool(np.isfinite(x))}
            for name, w, hp in (
                ("equal", np.ones(len(t.mass)), flat),
                ("bond", wb, None),
                ("bond_comb", wb, hc),
                ("app_comb", wa, hc),
            ):
                row[name] = rankcorr(mz, it, *v.sticks(t, sign, w, prec, hp), prec)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--model", default="artifacts/models/fragapp_groups/model.pt")
    ap.add_argument("--profile", default="artifacts/models/peakprofile_gnn1/model.pt")
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="artifacts/cmp/spectrum_rankcorr.parquet")
    a = ap.parse_args()
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer", "cos_vAll"])
    jobs = []
    for qid, g in w.groupby("qid"):
        if not g.is_answer.any():
            continue
        tr = g[g.is_answer].ik14.iloc[0]
        d = g[~g.is_answer].sort_values("cos_vAll", ascending=False).ik14
        jobs.append(((qid, tr), a.max_heavy, d.iloc[0] if len(d) else None))
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries, a.model, a.profile)) as p:
        rows = [r for res in p.imap_unordered(one_query, jobs) for r in res]
    d = pd.DataFrame(rows).merge(w.groupby("qid").split.first(), left_on="qid", right_index=True)
    d.to_parquet(a.out)
    V = ["equal", "bond", "bond_comb", "app_comb"]
    print(f"{len(d)} spectra; Spearman rank correlation, synthetic vs observed")
    for (sp, role), x in d.groupby(["split", "role"]):
        print(f"\n{sp} · {role} ({len(x)} spectra, {x.qid.nunique()} queries)")
        print(f"  {'spectrum':10s} {'p10':>6s} {'p25':>6s} {'median':>7s} {'p75':>6s} {'p90':>6s}")
        for v in V:
            q = np.nanquantile(x[v], [0.1, 0.25, 0.5, 0.75, 0.9])
            print(f"  {v:10s} " + " ".join(f"{z:6.2f}" for z in q))


if __name__ == "__main__":
    main()

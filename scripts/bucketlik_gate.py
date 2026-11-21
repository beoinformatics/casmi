"""Within-formula gate: likelihood of the observed spectrum per mass bucket under the
parent-aware appearance network (user's bucket view of the physics model, 2026-11-21).

Every candidate is scored on the same events: the mass buckets of the spectrum. A candidate's
ions are its fragments at H shifts k = -3..3, each present with probability p_f * h_fk (p_f the
network's appearance probability, h_fk the counted H-shift share). For a bucket,
P(peak) = 1 - prod (1 - p_f h_fk) over the candidate's ions in it.
  observed peaks (in range, >= 1 % of the base peak, not isotope-suspect):
      log max(P(peak), eps)          (eps: a peak no ion of the candidate explains)
  candidate buckets without an observed peak:   log(1 - P(peak))
Buckets where neither the spectrum nor the candidate has anything contribute ~0 for all.
Variants bucket_eps{e}; base = today's cosine. Queries with candidates > --max-heavy skipped.

share_nu{v} (user, 2026-11-21: the bucket sum is an intensity proxy): the candidate's predicted
intensity share of an observed peak, pi_j = (1 - v) Lambda_j / Lambda + v / N, Lambda_j the summed
p_f h_fk of its ions within tolerance, Lambda the sum over all its in-range ions, N the number of
observed peaks; score = sum_j o_j log pi_j, o_j the observed intensity shares (cross-entropy of
observed vs predicted spectrum). --known-ce: only spectra with a known collision energy.

  python scripts/bucketlik_gate.py --workers 3
"""

from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import fragapp_gate as fg  # noqa: E402 (scripts/ on path)
import numpy as np
import pandas as pd
from rdkit import Chem

from casmi.bondtable import energy_per_dof
from casmi.formula import M_H, M_PROTON
from casmi.physics import D13C, DA, KS, LOW, PPM, cosine

EPS = (0.01, 0.05)
NUS = (0.01, 0.05)


def init(phys: str, queries: str, model: str) -> None:
    fg.init(phys, queries, model)


def bucket_ll(t, p, hp, mz, it, prec, sign, eps_list):
    """Log-likelihood of the observed peaks and the candidate's absent buckets."""
    ions = (t.mass + sign * M_PROTON)[:, None] + KS[None, :] * M_H  # (K, 7)
    q = np.clip(p[:, None] * hp, 0.0, 0.999999)  # P(this ion shows)
    ok = (ions >= LOW) & (ions < prec - 0.5) & (q > 0)
    ions, q = ions[ok], q[ok]
    o = np.argsort(ions)
    ions, lq = ions[o], np.log1p(-q[o])  # log(1 - q), summed per bucket
    inten = it**2
    keep = (mz >= LOW) & (mz < prec - 0.5) & (inten >= 0.01 * inten.max())
    mz, inten = mz[keep], inten[keep]
    so = np.argsort(mz)
    mz, inten = mz[so], inten[so]
    iso = np.zeros(len(mz), bool)  # isotope-suspect: a stronger peak one 13C below
    for j in range(len(mz)):
        tol = max(mz[j] * PPM * 1e-6, DA)
        lo = np.searchsorted(mz, mz[j] - D13C - tol)
        hi = np.searchsorted(mz, mz[j] - D13C + tol, side="right")
        iso[j] = hi > lo and inten[lo:hi].max() > inten[j]
    obs = mz[~iso]
    cl = np.concatenate([[0.0], np.cumsum(lq)])
    tol = np.maximum(obs * PPM * 1e-6, DA)
    lo = np.searchsorted(ions, obs - tol)
    hi = np.searchsorted(ions, obs + tol, side="right")
    p_obs = 1 - np.exp(cl[hi] - cl[lo])  # P(peak) of the candidate at each observed peak
    # candidate buckets: merge ions closer than the tolerance; drop those with an observed peak
    if len(ions):
        t_ion = np.maximum(ions * PPM * 1e-6, DA)
        new = np.concatenate([[True], np.diff(ions) > t_ion[1:]])
        bid = np.cumsum(new) - 1
        b_lq = np.bincount(bid, weights=lq)
        b_mz = np.bincount(bid, weights=ions) / np.bincount(bid)
        has = np.zeros(len(b_mz), bool)
        if len(obs):
            bt = np.maximum(b_mz * PPM * 1e-6, DA)
            has = np.searchsorted(obs, b_mz - bt) < np.searchsorted(obs, b_mz + bt, side="right")
        absent = float(b_lq[~has].sum())  # sum of log(1 - P(peak)) over absent buckets
    else:
        absent = 0.0
    out = {f"bucket_eps{e}": float(np.log(np.maximum(p_obs, e)).sum()) + absent for e in eps_list}
    # intensity shares: expected intensity of a bucket ~ summed show probabilities of its ions
    qs = np.concatenate([[0.0], np.cumsum(q[o])])
    lam_obs = qs[hi] - qs[lo]
    lam_tot = max(float(q.sum()), 1e-12)
    o_sh = inten[~iso] / max(inten[~iso].sum(), 1e-12)
    for nu in NUS:
        pi = (1 - nu) * lam_obs / lam_tot + nu / max(len(obs), 1)
        out[f"share_nu{nu}"] = float((o_sh * np.log(pi)).sum())
    return out


def one_query(job) -> list[dict]:
    qid, max_heavy, known_ce = job
    spectra, cands = fg._Q[qid]
    if known_ce:
        spectra = [s for s in spectra if np.isfinite(s[4]) and s[4] > 0]
        if not spectra:
            return [{"qid": qid, "ik14": ik, "skipped": True} for ik, _ in cands]
    mols = [Chem.MolFromSmiles(s) for _, s in cands]
    if any(m is not None and m.GetNumAtoms() > max_heavy for m in mols):
        return [{"qid": qid, "ik14": ik, "skipped": True} for ik, _ in cands]
    out = []
    for ik, smi in cands:
        row = {"qid": qid, "ik14": ik, "skipped": False}
        t = fg._SC.table(smi)
        ff = fg.fragment_features(smi, t) if t is not None else None
        if t is None or ff is None:
            out.append(row)
            continue
        feats, frac = ff
        acc: dict[str, list] = {}
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            x = energy_per_dof(ce, prec, t.n_all)
            w = fg._SC.weights(t, smi, x, sign, ce)
            acc.setdefault("base", []).append(
                cosine(mz, it, *fg._SC.variants.sticks(t, sign, w, prec), prec)
            )
            p = fg.appearance(feats, frac, t.depth, sign > 0, x)
            hp = fg._SC.variants.counted_hp(t, sign > 0)
            for k, v in bucket_ll(t, p, hp, mz, it, prec, sign, EPS).items():
                acc.setdefault(k, []).append(v)
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--model", default="artifacts/models/fragapp_groups/model.pt")
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--known-ce", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/bucketlik_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries, a.model)) as pool:
        jobs = [(q, a.max_heavy, a.known_ce) for q in todo]
        for n, res in enumerate(pool.imap_unordered(one_query, jobs), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

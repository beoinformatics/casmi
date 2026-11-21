"""Within-formula gate: score a candidate by the likelihood of the observed peaks under the
parent-aware appearance network (user, 2026-11-21: revisit penalties for missing peaks now that
fragment appearance probabilities are calibrated).

Per candidate and spectrum, over its pieces (casmi.fragtable.observe, the training labels):
y = 1 clean peak, 1/c only shared peaks, 0 no peak at any of its ions (isotope-only pieces left
out); p = predicted appearance probability (mean over the piece's fragment rows).
  ll         sum of y log p + (1 - y) log(1 - p)
  ll_norm    ll / number of pieces
  ll_unexpl  ll - UNEXPLAINED for every observed peak (>= 1 % of the base peak, in range) that no
             piece of the candidate explains
Scores are averaged over the query's spectra; base = today's cosine. Report with
scripts/hshift_bound_report.py --bound <out> (or the shipped-form report).

  python scripts/fraglik_gate.py --workers 3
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
from casmi.fragtable import identities, observe
from casmi.physics import DA, KS, LOW, PPM, cosine

UNEXPLAINED = 3.0  # = -log(0.05): cost of an observed peak no piece explains


def init(phys: str, queries: str, model: str) -> None:
    fg.init(phys, queries, model)


def one_query(job) -> list[dict]:
    qid, max_heavy = job
    spectra, cands = fg._Q[qid]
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
        names, lid = np.unique(identities(t), return_inverse=True)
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
            p_row = fg.appearance(feats, frac, t.depth, sign > 0, x)
            ob = observe(t.mass, lid, w, mz, it**2, sign, prec)
            if ob is None:
                continue
            p = np.clip(
                np.bincount(lid, weights=p_row, minlength=len(names))
                / np.maximum(np.bincount(lid, minlength=len(names)), 1),
                1e-4,
                1 - 1e-4,
            )[ob.ids]
            y = np.where(ob.status == 1, 1.0, 0.0)
            fewest: dict[int, int] = {}
            contenders: dict[float, set] = {}
            for pk, _, loc, _, _ in ob.shared:
                contenders.setdefault(pk, set()).add(loc)
            for locs in contenders.values():
                for loc in locs:
                    fewest[loc] = min(fewest.get(loc, 10**9), len(locs))
            pos = {int(i): k for k, i in enumerate(ob.ids)}
            for loc, c in fewest.items():
                if ob.status[pos[loc]] == 2:
                    y[pos[loc]] = 1.0 / c
            use = ob.status != 3
            ll = float((y * np.log(p) + (1 - y) * np.log(1 - p))[use].sum())
            # observed peaks no piece explains (same intensity floor as observe)
            ok = (mz >= LOW) & (mz < prec - 0.5) & (it**2 >= 0.01 * (it**2).max())
            ions = np.sort((t.mass[:, None] + sign * M_PROTON + KS[None, :] * M_H).ravel())
            pk = mz[ok]
            tol = np.maximum(pk * PPM * 1e-6, DA)
            hit = np.searchsorted(ions, pk - tol) < np.searchsorted(ions, pk + tol, side="right")
            acc.setdefault("ll", []).append(ll)
            acc.setdefault("ll_norm", []).append(ll / max(int(use.sum()), 1))
            acc.setdefault("ll_unexpl", []).append(ll - UNEXPLAINED * float((~hit).sum()))
        out.append(row | {k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--phys", default="artifacts/models/physics_v1")
    ap.add_argument("--model", default="artifacts/models/fragapp_groups/model.pt")
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/cmp/fraglik_gate.parquet")
    a = ap.parse_args()
    with open(a.queries, "rb") as f:
        todo = list(pickle.load(f))
    part = Path(a.out).with_suffix(".partial.parquet")
    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["qid"] for r in rows}
    todo = [q for q in todo if q not in done][: a.limit or None]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.queries, a.model)) as pool:
        jobs = [(q, a.max_heavy) for q in todo]
        for n, res in enumerate(pool.imap_unordered(one_query, jobs), 1):
            rows += res
            if n % 25 == 0:
                pd.DataFrame(rows).to_parquet(part)
                print(f"{n}/{len(todo)} queries, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"done: {len(rows)} candidates, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

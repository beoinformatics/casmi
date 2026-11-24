"""How much of the top-3 peak intensity can each representation explain at all? (user, 2026-11-24:
fragments are 'lego chemistry', blind to rearrangements; would a formula lattice be more direct?)

For the true structure of every gate query, per query spectrum, the 3 largest measured peaks
(50 .. precursor - 0.5): the share of their intensity with an explanation
  formula     any sub-formula of the precursor formula (casmi.annotate, 10 ppm, the adduct's
              ion types; any H count within the annotation bounds)
  chance      the same with the peaks shifted by +0.4 Da (control: what tolerance alone gives)
  depth 1/2   an ion of a depth <= 1 / <= 2 fragment of the true structure, H shifts -3..+3 and
              isotopes (casmi.physics.sticks), within the same tolerance
  LP w256     Learned Physics w256 predicts >= 0.1 % of the spectrum there (gate peak pairs)

    python scripts/top3_coverage.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.annotate import annotate  # noqa: E402
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.io import low_precision  # noqa: E402
from casmi.physics import DA, LOW, PPM, frag_table, sticks  # noqa: E402

RDLogger.DisableLog("rdApp.*")
EPS = 1e-3


def covered(mz, smz):
    """Bool per peak: a stick within tolerance."""
    if not len(smz):
        return np.zeros(len(mz), bool)
    s = np.sort(smz)
    tol = np.maximum(mz * PPM * 1e-6, DA) + 0.005
    return np.searchsorted(s, mz + tol, side="right") > np.searchsorted(s, mz - tol)


def main() -> None:
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    ans = pd.read_parquet(
        "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
    )
    truth = ans[ans.is_answer].drop_duplicates("qid").set_index("qid")
    rows = []
    for qid, tr in truth.iterrows():
        smi = dict(Q[qid][1]).get(tr.ik14)
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None or m.GetNumAtoms() > 80:
            continue
        formula, mw = CalcMolFormula(m), Descriptors.ExactMolWt(m)
        tabs = {d: frag_table(smi, d, max_frag=30000) for d in (1, 2)}
        pairs_f = Path(f"artifacts/cmp/pairs_w256/{qid}.pkl")
        lp = pickle.load(open(pairs_f, "rb"))["pairs"].get(tr.ik14) if pairs_f.exists() else None
        spectra = [s for s in Q[qid][0] if len(s[0]) and not low_precision(s[0])]
        for si, (mz, it, prec, sign, _ce) in enumerate(spectra):
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            ok = (mz >= LOW) & (mz < prec - 0.5) & (it > 0)
            if ok.sum() < 3:
                continue
            adduct = adduct_from_mass(prec, mw)
            if adduct is None:
                continue
            fm, fi = mz[ok], it[ok] ** 2
            q = fi / fi.sum()
            top = np.argsort(-q)[:3]
            rec = {"qid": qid, "split": tr.split, "share_top3": q[top].sum()}
            w = q[top] / q[top].sum()
            rec["formula"] = (w * annotate(formula, fm[top], prec, adduct).ok).sum()
            rec["chance"] = (w * annotate(formula, fm[top] + 0.4, prec, adduct).ok).sum()
            for d, t in tabs.items():
                if t is None:
                    rec[f"depth{d}"] = np.nan
                    continue
                z, _ = sticks(t, sign, np.ones(len(t.mass)))
                rec[f"depth{d}"] = (w * covered(fm[top], z)).sum()
            if lp is not None and si < len(lp):
                o, p = lp[si]
                mm = o > 0
                if mm.sum() == len(fm):  # same peaks, same order as the gate's alignment
                    pp = p[mm] / p.sum() if p.sum() > 0 else np.zeros(mm.sum())
                    rec["LP_w256"] = (w * (pp[top] >= EPS)).sum()
            rows.append(rec)
    r = pd.DataFrame(rows)
    cols = ["formula", "chance", "depth1", "depth2", "LP_w256"]
    print(
        f"{r.qid.nunique()} queries, {len(r)} spectra; top-3 peaks carry {r.share_top3.mean():.2f} "
        "of the spectrum's intensity"
    )
    print(
        "share of top-3 intensity with an explanation (intensity-weighted, higher = more covered)"
    )
    t = pd.concat(
        [r[cols].mean().rename("all")] + [g[cols].mean().rename(n) for n, g in r.groupby("split")],
        axis=1,
    )
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()

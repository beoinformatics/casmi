"""Would a third cleavage step (and larger H shifts) explain more of the spectrum?

Per gate query (artifacts/cmp/count_queries.pkl) and spectrum: intensity share of peaks in
[50, precursor - 0.5] matched (max(15 ppm, 3 mDa)) by some fragment ion, for the true structure
and for the decoy isomers (median over decoys), under fragment depth 2 / 3 and H shifts +-3 / +-6.
Chance level: the same spectrum shifted by -0.4 Da. A deeper table only helps ranking if it
explains more for the truth than for the decoys.

    python scripts/depth_coverage.py --limit 120 --out build/depth_coverage.csv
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
from rdkit import Chem
from rdkit.Chem import Descriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.fragment import FragmentConfig, enumerate_fragments  # noqa: E402

H, P = 1.007825, 1.007276
ION = {+1: [P], -1: [-P]}
EXTRA = {"[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+Cl]-": 34.969402}
SETTINGS = [("d2 h3", 2, 3), ("d2 h6", 2, 6), ("d3 h3", 3, 3), ("d3 h6", 3, 6)]
CAP = 40000


def explained(mz, it, prec, ions):
    keep = (mz >= 50) & (mz <= prec - 0.5)
    mz, it = mz[keep], it[keep]
    if it.sum() <= 0 or not len(ions):
        return np.nan
    j = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1)
    d = np.minimum(np.abs(ions[j] - mz), np.abs(ions[j - 1] - mz))
    return float(it[d <= np.maximum(15e-6 * mz, 0.003)].sum() / it.sum())


def ion_masses(masses, shifts, sign, adduct):
    base = list(ION[sign]) + ([EXTRA[adduct]] if adduct in EXTRA else [])
    k = np.arange(-shifts, shifts + 1) * H
    return np.unique((masses[:, None, None] + k[None, :, None] + np.array(base)[None, None, :]).ravel())


def one(job):
    qid, spectra, cands, truth = job
    mw = Descriptors.ExactMolWt(Chem.MolFromSmiles(cands[0][1]))
    frags = {}
    for ik, smi in cands:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumHeavyAtoms() > 45:
            return []
        frags[ik] = {}
        for d in (2, 3):
            fr = enumerate_fragments(m, FragmentConfig(max_depth=d, max_fragments=CAP))
            if fr is None:
                return []
            frags[ik][d] = fr.masses[fr.depth > 0]
    rows = []
    for mz, it, prec, sign, _ce in spectra:
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        add = adduct_from_mass(prec, mw) or ""
        for name, d, h in SETTINGS:
            ions = {ik: ion_masses(frags[ik][d], h, int(sign), add) for ik in frags}
            for shift, tag in ((0.0, ""), (-0.4, "_chance")):
                vals = {ik: explained(mz + shift, it, prec, ions[ik]) for ik in frags}
                dec = [v for ik, v in vals.items() if ik != truth]
                rows.append(dict(qid=qid, setting=name, kind="truth" + tag, share=vals.get(truth, np.nan)))
                rows.append(dict(qid=qid, setting=name, kind="decoys" + tag, share=np.nanmedian(dec) if dec else np.nan))
                if not tag:  # rank of the truth by explained share (ties averaged)
                    v = np.array([vals[k] for k in frags])
                    t = vals.get(truth, np.nan)
                    rr = 1 / (1 + (v > t).sum() + ((v == t).sum() - 1) / 2) if np.isfinite(t) else np.nan
                    rows.append(dict(qid=qid, setting=name, kind="rr", share=rr))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="artifacts/cmp/count_queries.pkl")
    ap.add_argument("--scores", default="artifacts/cmp/count_var.parquet")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="build/depth_coverage.csv")
    a = ap.parse_args()
    Q = pickle.load(open(a.queries, "rb"))
    w = pd.read_parquet(a.scores, columns=["qid", "split", "ik14", "is_answer"])
    truth = w[w.is_answer].groupby("qid").ik14.first().to_dict()
    split = w.groupby("qid").split.first().to_dict()
    qids = sorted(q for q in Q if q in truth)
    rng = np.random.default_rng(0)
    qids = list(rng.permutation(qids))[: a.limit]
    jobs = [(q, Q[q][0], Q[q][1], truth[q]) for q in qids]
    rows, t0 = [], time.time()
    with Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(one, jobs), 1):
            rows += r
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d["split"] = d.qid.map(split)
    d.to_csv(a.out, index=False)
    per_q = d.groupby(["setting", "kind", "qid"]).share.mean().reset_index()
    t = per_q.groupby(["setting", "kind"]).share.mean().unstack()
    print(f"\n{per_q.qid.nunique()} queries; explained intensity share (0-1) and MRR of the truth by share")
    print(t[["truth", "decoys", "truth_chance", "decoys_chance", "rr"]].round(3).to_string())


if __name__ == "__main__":
    main()

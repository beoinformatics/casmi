"""Count ion-variant statistics on training spectra -> artifacts/cleave/variants.json.

"One fragment, one budget" (user, 2026-11-20): a fragment's unit is split over ion variants;
the split ratios are counted here (no fitting), on the same family-honest training spectra as
the bond table (artifacts/cleave/labels_all.parquet). Per spectrum, for each piece of every
single cleavage (bridge bond or ring opening) and for the precursor itself:

  hshift    which H shifts k = -3..3 match a peak (m/z = m_piece +- m_proton + k m_H), keyed by
            polarity / kind (bridge, ring) / element of the cut atom inside the piece / cut bond
            order, with a per-polarity fallback. Counts of matches per k.
  cation    [M+Na]+ / [M+K]+ spectra: matches of the cation-retaining ion [piece + Na]+ vs the
            protonated [piece + H]+ (k = -3..3), per adduct.
  losses    rearrangement losses that are not bond cleavages of the heavy-atom graph (CO from
            rings, 2 CO) and losses after a cleavage (H2O, CO + H2O): P(peak at ion - loss | ion
            observed), for pieces whose composition allows the loss, minus the chance rate
            measured at a control offset (loss mass + 0.05 Da: same nominal mass); separately for the precursor.

    python scripts/build_variant_table.py --spectra 100000 --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from build_bond_table import events  # noqa: E402  (scripts/ on sys.path when run as a script)
from rdkit import Chem, RDLogger

from casmi import chem
from casmi.candidates.library import SpectralLibrary
from casmi.formula import M_H, M_PROTON

RDLogger.DisableLog("rdApp.*")
KS = np.arange(-3, 4)
M_NA, M_K = 22.989218, 38.963158  # cation masses (ion = neutral piece + cation)
M_CO, M_H2O = 27.994915, 18.010565
# name: (mass, needs C, needs O)
LOSSES = {
    "CO": (M_CO, 1, 1),
    "2CO": (2 * M_CO, 2, 2),
    "H2O": (M_H2O, 0, 1),
    "CO+H2O": (M_CO + M_H2O, 1, 2),
}
CONTROL = 0.05  # Da: chance-match offset (same nominal mass, outside the 3 mDa tolerance)
CATIONS = {"[M+Na]+": M_NA, "[M+K]+": M_K}


def hkey(pos: bool, kind: str, el: str, order: str) -> str:
    return f"{'+' if pos else '-'}|{kind}|{el}|{order}"


def has_peak(mz_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    tol = np.maximum(x * 10e-6, 0.003)
    return np.searchsorted(mz_sorted, x + tol, side="right") > np.searchsorted(mz_sorted, x - tol)


def one(job):
    mz, it, smiles, positive, prec, adduct = job
    mol = Chem.MolFromSmiles(smiles)
    out = Counter()
    if mol is None or mol.GetNumAtoms() > 80 or not len(mz):
        return out
    it = it**2
    keep = (mz < prec - 0.5) & (it >= 0.01 * it.max())
    mz = np.sort(mz[keep])
    if not len(mz):
        return out
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    am = np.array(
        [
            chem.element_mass(s) + a.GetTotalNumHs() * M_H
            for s, a in zip(sym, mol.GetAtoms(), strict=True)
        ]
    )
    sign = 1.0 if positive else -1.0
    bonds = list(mol.GetBonds())
    cation = CATIONS.get(adduct)

    def piece_stats(atoms, key):
        m = am[list(atoms)].sum()
        if m < 50 or m > prec - 0.5:
            return
        ions = m + sign * M_PROTON + KS * M_H
        hit = has_peak(mz, ions)
        for k, h in zip(KS, hit, strict=True):
            out[("h", key, int(k))] += int(h)
        out[("hn", key)] += 1
        pol = "+" if positive else "-"
        for k, h in zip(KS, hit, strict=True):
            out[("h", pol, int(k))] += int(h)
        out[("hn", pol)] += 1
        if cation is not None:
            out[("cat_n", adduct)] += 1
            out[("cat_h", adduct)] += int(hit.any())
            out[("cat_c", adduct)] += int(has_peak(mz, np.array([m + cation]))[0])
        if hit.any():
            nc = sum(sym[i] == "C" for i in atoms)
            no = sum(sym[i] == "O" for i in atoms)
            best = ions[np.argmax(hit)]
            for name, (lm, c, o) in LOSSES.items():
                if nc >= c and no >= o:
                    out[("loss_n", name)] += 1
                    out[("loss_k", name)] += int(has_peak(mz, np.array([best - lm]))[0])
                    out[("loss_ctl", name)] += int(has_peak(mz, np.array([best - lm - CONTROL]))[0])

    for kind, bidx, a, b in events(mol):
        for side in (a, b):
            bd = bonds[bidx[0]]
            u, v = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
            el = sym[u] if u in side else sym[v]
            order = "a" if bd.GetIsAromatic() else str(int(bd.GetBondTypeAsDouble()))
            piece_stats(side, hkey(positive, kind, el, order))
    # precursor losses
    nc, no = sym.count("C"), sym.count("O")
    for name, (lm, c, o) in LOSSES.items():
        if nc >= c and no >= o:
            out[("ploss_n", name)] += 1
            out[("ploss_k", name)] += int(has_peak(mz, np.array([prec - lm]))[0])
            out[("ploss_ctl", name)] += int(has_peak(mz, np.array([prec - lm - CONTROL]))[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="artifacts/cleave/variants.json")
    args = ap.parse_args()
    t = pq.read_table(
        "artifacts/cleave/labels_all.parquet",
        columns=["row", "smiles", "mode", "max_mz", "adduct"],
    ).to_pandas()
    t = t.drop_duplicates("row")
    # all Na / K adduct spectra (rare) + a random sample of the rest
    cat = t[t.adduct.isin(list(CATIONS))]
    rest = t[~t.adduct.isin(list(CATIONS))].sample(max(args.spectra - len(cat), 0), random_state=0)
    t = pd.concat([cat.head(args.spectra // 4), rest])
    print(f"{len(t)} spectra ({t.adduct.isin(list(CATIONS)).sum()} Na/K)", flush=True)
    lib = SpectralLibrary("artifacts/library")
    jobs = []
    for r, smi, mode, prec, add in zip(t.row, t.smiles, t["mode"], t.max_mz, t.adduct, strict=True):
        mz, it = lib.spectrum(r)
        jobs.append((np.array(mz, float), np.array(it, float), smi, mode == "positive", prec, add))
    del lib
    tot, t0 = Counter(), time.time()
    with Pool(args.workers) as pool:
        for i, c in enumerate(pool.imap_unordered(one, jobs, chunksize=64), 1):
            tot.update(c)
            if i % 20000 == 0:
                print(f"  {i} spectra, {time.time() - t0:.0f}s", flush=True)
    res = {"hshift": {}, "hshift_n": {}, "cation": {}, "loss": {}, "precursor_loss": {}}
    for key, v in tot.items():
        if key[0] == "h":
            res["hshift"].setdefault(key[1], [0] * len(KS))[int(key[2]) + 3] = v
        elif key[0] == "hn":
            res["hshift_n"][key[1]] = v
    for add in CATIONS:
        n = tot[("cat_n", add)]
        if n:
            res["cation"][add] = {
                "n": n,
                "p_h": tot[("cat_h", add)] / n,
                "p_cation": tot[("cat_c", add)] / n,
            }
    for name in LOSSES:
        for pre, dst in (("loss", "loss"), ("ploss", "precursor_loss")):
            n = tot[(f"{pre}_n", name)]
            if n:
                k, c = tot[(f"{pre}_k", name)] / n, tot[(f"{pre}_ctl", name)] / n
                res[dst][name] = {"n": n, "p": k, "chance": c, "rate": max(k - c, 0.0)}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for pol in ("+", "-"):
        h = np.array(res["hshift"].get(pol, [0] * 7), float)
        print(f"H shift {pol} (k=-3..3): {np.round(h / max(h.sum(), 1), 3).tolist()}")
    print("cation:", json.dumps(res["cation"]))
    print("losses after an observed ion:", json.dumps(res["loss"]))
    print("precursor losses:", json.dumps(res["precursor_loss"]))
    print(f"{len(res['hshift'])} H-shift keys, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

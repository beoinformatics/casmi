"""How much of a spectrum can Tally's fragment generation explain? (user question, 9 Dec)

For the paired-gate queries (np_tune, np_holdout, nplib_holdout; the answer structure's own
spectra as the gate draws them, top 32 peaks as the model sees them), each peak is assigned to
the first matching class, at Tally's tolerance (20 ppm, >= 3 mDa) on neutral masses:

  piece       an enumerated piece (<= 2 cuts, casmi.sheets.sheet3) at exactly its mass
  piece+-H    a piece at + k H, k in -1, 1, 2, 3 (the rung-3 comb)
  piece-2H    a piece at - 2 H (comb2)
  piece-loss  a piece minus one of NEUTRAL_LOSSES (comb2), + k H for k in -1, 0, 1
  subformula  any sub-formula of the molecular formula (the isomer-agnostic ceiling: a mass
              a rearranged fragment could have; nothing in Tally sees these)
  none        nothing above

A chance control classifies the same spectra against a decoy: the answer of another query with
the closest mass and a different formula. Real signal = true - decoy.

Reports the intensity share (relative to the base peak, averaged per spectrum) and the peak
share per class and split. Peaks within 1.5 Da of the precursor are left out (the precursor
token is excluded from the comb too).

    python scripts/explained_intensity.py [--limit N]
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from casmi import chem
from casmi.bondtable import BarrierTable
from casmi.candidates.library import SpectralLibrary
from casmi.models.sheetnet2 import NEUTRAL_LOSSES
from casmi.sheets import M_H_ATOM, sheet3

RDLogger.DisableLog("rdApp.*")
MONO = {"C": 12.0, "H": 1.00782503, "N": 14.0030740, "O": 15.9949146, "S": 31.9720707,
        "P": 30.9737620, "F": 18.9984032, "Cl": 34.9688527, "Br": 78.9183376, "I": 126.904473}  # fmt: skip
CLASSES = ["piece", "piece+-H", "piece-2H", "piece-loss", "subformula", "none"]


def tol(m: np.ndarray) -> np.ndarray:
    return np.maximum(m * 20e-6, 0.003)


def match(n: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(len(n),) bool: each neutral peak mass within tolerance of some target."""
    if len(targets) == 0:
        return np.zeros(len(n), bool)
    t = np.sort(targets)
    i = np.searchsorted(t, n)
    lo = t[np.clip(i - 1, 0, len(t) - 1)]
    hi = t[np.clip(i, 0, len(t) - 1)]
    return (np.abs(n - lo) <= tol(n)) | (np.abs(n - hi) <= tol(n))


def subformula_masses(mol: Chem.Mol) -> np.ndarray:
    counts: dict[str, int] = {}
    for a in mol.GetAtoms():
        counts[a.GetSymbol()] = counts.get(a.GetSymbol(), 0) + 1
        counts["H"] = counts.get("H", 0) + a.GetTotalNumHs()
    elems = [e for e in counts if e != "H" and e in MONO]
    ranges = [range(counts[e] + 1) for e in elems]
    heavy = np.array([sum(c * MONO[e] for c, e in zip(combo, elems, strict=True))
                      for combo in itertools.product(*ranges)])  # fmt: skip
    h = np.arange(counts.get("H", 0) + 1) * MONO["H"]
    return (heavy[:, None] + h[None, :]).ravel()


def classify(n: np.ndarray, pieces: np.ndarray, subf: np.ndarray) -> np.ndarray:
    cls = np.full(len(n), CLASSES.index("none"))
    done = np.zeros(len(n), bool)

    def take(name: str, targets: np.ndarray) -> None:
        nonlocal done
        hit = match(n, targets) & ~done
        cls[hit] = CLASSES.index(name)
        done |= hit

    take("piece", pieces)
    take("piece+-H", np.concatenate([pieces + k * M_H_ATOM for k in (-1, 1, 2, 3)]))
    take("piece-2H", pieces - 2 * M_H_ATOM)
    losses = np.array(list(NEUTRAL_LOSSES.values()))
    take("piece-loss", np.concatenate([(pieces[:, None] - losses[None, :] + k * M_H_ATOM).ravel()
                                       for k in (-1, 0, 1)]))  # fmt: skip
    take("subformula", subf)
    return cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-peaks", type=int, default=32)
    a = ap.parse_args()
    w = pd.read_parquet("artifacts/cache/rk_026r_windows.parquet", columns=["qid", "split", "ik14", "is_answer"])
    ans = w[w.is_answer].drop_duplicates("qid").set_index("qid")
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", sorted(set(ans.ik14)))]).to_pandas().itertuples(index=False))  # fmt: skip
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    rows, t0 = [], time.time()
    qids = [q for q in ans.index if q in qr.index][: a.limit or None]
    mols = {q: Chem.MolFromSmiles(smi.get(ans.ik14[q], "")) for q in qids}
    mols = {q: m for q, m in mols.items() if m is not None}
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mass = {q: ExactMolWt(m) for q, m in mols.items()}
    form = {q: CalcMolFormula(m) for q, m in mols.items()}
    sheets: dict = {}

    def pieces_of(q):
        if q not in sheets:
            sh = sheet3(mols[q], bar)
            sheets[q] = None if sh is None else (np.asarray(sh.mass, float), subformula_masses(mols[q]))
        return sheets[q]

    for i, q in enumerate(mols):
        # chance control: the answer of another query, closest in mass, different formula
        others = [o for o in mols if o != q and form[o] != form[q]]
        decoy = min(others, key=lambda o: abs(mass[o] - mass[q]))
        both = {"true": pieces_of(q), "decoy": pieces_of(decoy)}
        if both["true"] is None or both["decoy"] is None:
            continue
        for row, ad in zip(qr.rows[q], qr.adducts[q], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(it) == 0:
                continue
            if len(it) > a.max_peaks:
                top = np.argpartition(-it, a.max_peaks - 1)[: a.max_peaks]
                mz, it = mz[top], it[top]
            it = it / it.max()
            offset = pmz - chem.neutral_mass(pmz, str(ad))
            for which, (pieces, subf) in both.items():
                cls = classify(mz - offset, pieces, subf)
                for c in range(len(CLASSES)):
                    m = cls == c
                    rows.append({"qid": q, "split": ans.split[q], "row": int(row), "which": which,
                                 "cls": CLASSES[c], "int_share": float(it[m].sum() / it.sum()),
                                 "n_share": float(m.mean()), "n_pieces": len(pieces)})  # fmt: skip
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(qids)} ({(time.time() - t0) / (i + 1):.1f} s/query)", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet("build/explained_intensity.parquet")
    print(f"\nspectra {d.row.nunique()}, queries {d.qid.nunique()}, pieces per molecule median "
          f"{d.groupby('qid').n_pieces.first().median():.0f}")
    for key, label in (("int_share", "intensity share (relative to base peak, mean over spectra)"),
                       ("n_share", "share of the top-32 peaks")):
        print(f"\n{label}, in %; higher = more of the spectrum has a representation. "
              "'decoy' = the same spectra classified against another molecule of similar mass "
              "(chance level); 'excess' = true - decoy:")
        t = d.pivot_table(index=["split", "which"], columns="cls", values=key, aggfunc="mean")[CLASSES]
        out = []
        for split in [*sorted(d.split.unique()), "all"]:
            sub = d if split == "all" else d[d.split == split]
            tt = sub.pivot_table(index="which", columns="cls", values=key, aggfunc="mean")[CLASSES]
            for which in ("true", "decoy"):
                out.append(pd.Series(tt.loc[which], name=(split, which)))
            out.append(pd.Series(tt.loc["true"] - tt.loc["decoy"], name=(split, "excess")))
        print((pd.DataFrame(out) * 100).round(1).to_string())


if __name__ == "__main__":
    main()

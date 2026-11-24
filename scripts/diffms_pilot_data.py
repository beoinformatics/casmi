"""DiffMS pilot inputs (decision 2026-11-24: DiffMS out of the box as the class-3 generator).

Writes a dataset directory in DiffMS's MassSpecGym layout for a sample of within-formula gate
queries (np_holdout + nplib_holdout), so its own test pipeline (spec2mol_main.py, test_only)
generates structures for them:
  labels.tsv   spec, formula, smiles (the truth: DiffMS uses only its heavy atoms as graph nodes,
               i.e. the formula, which is given; bonds are generated), inchikey, instrument
  split.tsv    name, split (all 'test')
  subformulae/default_subformulae/<spec>.json   MIST sub-formula file: cand_form, cand_ion,
               output_tbl {formula: neutral fragment formulas, ms2_inten (max 1), ions}
  queries.tsv  spec, qid, split, truth ik14, seen_msg (truth in MassSpecGym), in_coconut,
               in_train: for reporting on truths outside DiffMS's training data

Peaks: casmi.formula_words annotation against the truth's formula, the best alternative per peak
(smallest |ppm|); even-electron ions (half-integer DBE) as [f+H]+, radicals as [M]+, retained
Na+/K+ as [M+Na]+ / [M+K]+. Positive mode only (MIST knows only positive adducts); elements
C, O, P, N, S, Cl, F (+ H) only (DiffMS's atom set). One spectrum per query: the one whose top-10
peaks have the most annotated intensity.

    python scripts/diffms_pilot_data.py --n 40 --out data/external/diffms_pilot
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.formula_words import HEAVY, LOW, annotate, dbe, vocabulary  # noqa: E402
from casmi.io import low_precision  # noqa: E402

RDLogger.DisableLog("rdApp.*")
ION = {  # our test adducts -> MIST ION_LST names (positive mode only)
    "[M+H]+": "[M+H]+",
    "[M+NH4]+": "[M+H3N+H]+",
    "[M+Na]+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
}
INSTR = {"timstof": "Bruker Q-ToF (LCMS)", "qtof": "Q-ToF (LCMS)", "orbitrap": "Orbitrap (LCMS)"}
ALLOWED = {"C", "O", "P", "N", "S", "Cl", "F", "H"}
MAX_PEAKS = 10


def formula_str(counts: np.ndarray, h: int, extra: str = "") -> str:
    """Hill-order formula from heavy counts (HEAVY order) + H (+ a carrier element)."""
    el = dict(zip(HEAVY, counts.tolist(), strict=True))
    el["H"] = int(h)
    if extra:
        el[extra] = el.get(extra, 0) + 1
    order = ["C", "H"] + sorted(k for k in el if k not in ("C", "H"))
    return "".join(f"{k}{el[k] if el[k] > 1 else ''}" for k in order if el.get(k, 0) > 0)


def subform(s: str, mz, it, prec: float, adduct: str) -> tuple[dict, float]:
    """MIST sub-formula dict for one spectrum, and the annotated share of its top-10 intensity."""
    mz, w = np.asarray(mz, float), np.asarray(it, float) ** 2
    ok = (mz >= LOW) & (mz < prec - 0.5) & (w > 0)
    mz, w = mz[ok], w[ok]
    if not len(mz):
        return {"cand_form": s, "cand_ion": ION[adduct], "output_tbl": None}, 0.0
    top = np.argsort(-w)[:MAX_PEAKS]
    mz, w = mz[top], w[top] / w[top].max()
    v = vocabulary(s, prec, adduct)
    a = annotate(v, mz)
    frags, intens, ions = [], [], []
    carrier = {"[M+Na]+": "Na", "[M+K]+": "K"}.get(adduct, "")
    for p in range(len(mz)):
        j = np.flatnonzero(a.peak == p)
        if not len(j):
            continue
        j = j[np.argmin(np.abs(a.ppm[j]))]
        k, h = int(a.word[j]), int(a.h[j])
        if v.carrier[k]:  # adduct ion retained: neutral fragment + Na / K
            frags.append(formula_str(v.counts[k], h))
            ions.append(f"[M+{carrier}]+")
        elif (2 * dbe(v.counts[k], h)) % 2:  # half-integer DBE: even-electron [f+H]+
            frags.append(formula_str(v.counts[k], h - 1))
            ions.append("[M+H]+")
        else:  # odd-electron radical cation
            frags.append(formula_str(v.counts[k], h))
            ions.append("[M]+")
        intens.append(float(w[p]))
    tbl = {"formula": frags, "ms2_inten": intens, "ions": ions} if frags else None
    share = float(sum(intens) / w.sum()) if len(w) else 0.0
    return {"cand_form": s, "cand_ion": ION[adduct], "output_tbl": tbl}, share


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="queries (half np, half nplib)")
    ap.add_argument("--out", default="data/external/diffms_pilot")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "subformulae" / "default_subformulae").mkdir(parents=True, exist_ok=True)
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    inst = pickle.load(open("artifacts/cmp/count_query_instruments.pkl", "rb"))
    w = pd.read_parquet(
        "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
    )
    truth = w[w.is_answer].drop_duplicates("qid").set_index("qid")
    seen = pd.read_csv("build/msg_seen.csv").drop_duplicates("qid").set_index("qid").seen
    db = pd.read_parquet(
        "artifacts/db/candidates.parquet", columns=["ik14", "in_coconut", "in_train"]
    )
    db = db.drop_duplicates("ik14").set_index("ik14")
    rows = []
    for qid, tr in truth.iterrows():
        smi = dict(Q[qid][1]).get(tr.ik14)
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None or not ({x.GetSymbol() for x in m.GetAtoms()} <= ALLOWED):
            continue
        if Chem.GetFormalCharge(m) != 0:
            continue
        s, mw = CalcMolFormula(m), Descriptors.ExactMolWt(m)
        best = None
        for si, (mz, it, prec, sign, _ce) in enumerate(Q[qid][0]):
            if sign < 0 or not len(mz) or low_precision(np.asarray(mz, float)):
                continue
            ad = adduct_from_mass(prec, mw)
            if ad not in ION:
                continue
            d, share = subform(s, mz, it, prec, ad)
            if d["output_tbl"] is not None and (best is None or share > best[1]):
                ww = np.asarray(it, float) ** 2
                pk = list(
                    zip(np.asarray(mz, float).tolist(), (ww / ww.max()).tolist(), strict=True)
                )
                best = (d, share, si, pk, float(prec))
        if best is None:
            continue
        fams = inst.get(qid) or []
        fam = fams[best[2]] if best[2] < len(fams) else "other"
        rows.append(
            {"qid": qid, "split": tr.split, "smiles": smi, "formula": s, "ik14": tr.ik14,
             "inchikey": Chem.MolToInchiKey(m), "instrument": INSTR.get(fam, "Unknown (LCMS)"),
             "d": best[0], "share": best[1], "peaks": best[3], "prec": best[4], "seen_msg": bool(seen.get(qid, False)),
             "in_coconut": bool(db.in_coconut.get(tr.ik14, False)),
             "in_train": bool(db.in_train.get(tr.ik14, False))}
        )  # fmt: skip
    r = pd.DataFrame(rows)
    rng = np.random.default_rng(a.seed)
    # half the sample from truths outside DiffMS's training data (neither MassSpecGym nor
    # COCONUT), so the class-3 result is measured where it cannot be memorisation
    r["unseen"] = ~r.seen_msg & ~r.in_coconut
    print(f"unseen truths among eligible: {int(r.unseen.sum())} of {len(r)}", flush=True)
    parts = []
    for _flag, g in r.groupby("unseen"):
        parts.append(g.iloc[rng.permutation(len(g))[: a.n // 2]])
    pick = pd.concat(parts).reset_index(drop=True)
    pick["spec"] = [f"casmi{i:04d}" for i in range(len(pick))]
    (out / "spec_files").mkdir(exist_ok=True)
    for r_ in pick.itertuples():
        (out / "subformulae" / "default_subformulae" / f"{r_.spec}.json").write_text(
            json.dumps(r_.d)
        )
        # minimal MIST .ms file: DiffMS's loader lists spectra by these files
        peaks = "\n".join(f"{m:.5f} {i:.5f}" for m, i in r_.peaks)
        (out / "spec_files" / f"{r_.spec}.ms").write_text(
            f">compound {r_.spec}\n>formula {r_.formula}\n>parentmass {r_.prec:.5f}\n"
            f">ionization {r_.d['cand_ion']}\n>instrumentation {r_.instrument}\n\n"
            f">ms2peaks\n{peaks}\n"
        )
    pick[["spec", "formula", "smiles", "inchikey", "instrument"]].to_csv(
        out / "labels.tsv", sep="\t", index=False
    )
    pd.DataFrame({"name": pick.spec, "split": "test"}).to_csv(
        out / "split.tsv", sep="\t", index=False
    )
    cols = ["spec", "qid", "split", "ik14", "seen_msg", "in_coconut", "unseen", "share"]
    pick[cols].to_csv(out / "queries.tsv", sep="\t", index=False)
    print(
        f"{len(r)} eligible queries (positive mode, DiffMS elements); picked {len(pick)}: "
        f"{pick.split.value_counts().to_dict()}; truth in MassSpecGym {pick.seen_msg.mean():.2f}, "
        f"in COCONUT {pick.in_coconut.mean():.2f}, in train {pick.in_train.mean():.2f}; "
        f"top-10 intensity annotated median {pick.share.median():.2f} -> {out}"
    )


if __name__ == "__main__":
    main()

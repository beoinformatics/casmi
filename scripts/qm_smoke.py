"""Smoke test: do GFN2-xTB cleavage energies help classic fragment assignment rank isomers?

Small CHO-only np_holdout queries (answer <= --max-heavy heavy atoms); per query the answer and its
top --rivals same-formula rivals by two-tower score (diag-window parquet). For each molecule, its
single-cleavage fragments (casmi.fragment, depth 1) are H-capped (the fragment SMILES re-parses as
a closed-shell molecule) and get an xTB single-point energy on an MMFF geometry; the cleavage cost
is the hydrogenolysis energy E(A+H) + E(B+H) - E(M) - E(H2) in kcal/mol (a bond-strength proxy).

Scores per molecule (mean over the query's spectra; peaks below precursor - 0.5, raw intensity):
  plain    explained intensity share: a peak counts if some fragment ion matches
           ([f + H]+ / [f - H]- with -2..+2 H, 10 ppm / 3 mDa)
  qm(T)    each explained peak weighted by exp(-E_min / T) of its cheapest matching cleavage
Reported: MRR of the answer among its candidates for two-tower, plain and qm(T), T in kcal/mol.
Every T is shown (no tuning on these queries).

    python scripts/qm_smoke.py artifacts/cmp/classic_frag.parquet --max-queries 15
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build_queries  # noqa: E402

from casmi import splits  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.formula import M_H, M_PROTON  # noqa: E402
from casmi.fragment import FragmentConfig, enumerate_fragments  # noqa: E402

RDLogger.DisableLog("rdApp.*")
HARTREE_KCAL = 627.509
ANG_BOHR = 1.0 / 0.529177
_E: dict[str, float] = {}


def heavy(formula: str) -> int:
    return sum(int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula) if e != "H")


def xtb_energy(smiles: str) -> float:
    """GFN2-xTB single point (kcal/mol) on an ETKDG + MMFF geometry; NaN on failure."""
    if smiles in _E:
        return _E[smiles]
    from tblite.interface import Calculator

    e = np.nan
    m = Chem.MolFromSmiles(smiles)
    if m is not None:
        mh = Chem.AddHs(m)
        try:
            if AllChem.EmbedMolecule(mh, randomSeed=0) == 0:
                AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
                num = np.array([a.GetAtomicNum() for a in mh.GetAtoms()])
                xyz = mh.GetConformer().GetPositions() * ANG_BOHR
                calc = Calculator("GFN2-xTB", num, xyz, charge=Chem.GetFormalCharge(mh))
                calc.set("verbosity", 0)
                e = float(calc.singlepoint().get("energy")) * HARTREE_KCAL
        except Exception:
            e = np.nan
    _E[smiles] = e
    return e


def cleavages(smiles: str):
    """(fragment masses (K,), cleavage cost per fragment (K,) kcal/mol; 0 for the intact
    molecule, NaN where xTB or the capping failed)."""
    m = Chem.MolFromSmiles(smiles)
    fr = enumerate_fragments(m, FragmentConfig(max_depth=1))
    e_m, e_h2 = xtb_energy(Chem.MolToSmiles(m)), xtb_energy("[H][H]")
    # fragment SMILES from a stereo-free, Kekulé copy (same atom indices): broken stereo
    # double bonds and opened aromatic rings then write and re-parse cleanly
    mk = Chem.Mol(m)
    Chem.RemoveStereochemistry(mk)
    Chem.Kekulize(mk, clearAromaticFlags=True)
    cost = np.full(len(fr.masses), np.nan)
    cost[0] = 0.0
    for i in range(1, len(fr.masses)):
        j = fr.partner[i]
        if j < 0:
            continue
        try:
            sa = Chem.MolFragmentToSmiles(mk, sorted(fr.atoms[i]), kekuleSmiles=True)
            sb = Chem.MolFragmentToSmiles(mk, sorted(fr.atoms[j]), kekuleSmiles=True)
        except Exception:
            continue
        ea, eb = xtb_energy(sa), xtb_energy(sb)
        cost[i] = ea + eb - e_m - e_h2
    return fr.masses, cost


def score(masses, cost, spectra, precs, pos, temps, ppm=10.0, da=0.003):
    """Per spectrum: plain share and qm-weighted shares; mean over spectra."""
    shifts = np.arange(-2, 3) * M_H
    out = {"plain": [], **{f"qm{t}": [] for t in temps}}
    for (mz, it), p, ps in zip(spectra, precs, pos, strict=True):
        mz, it = np.asarray(mz, float), np.asarray(it, float) ** 2  # library: sqrt intensities
        keep = mz < p - 0.5
        mz, it = mz[keep], it[keep]
        if not len(mz) or it.sum() <= 0:
            continue
        ion = masses[:, None] + (M_PROTON if ps else -M_PROTON) + shifts[None, :]  # (K, 5)
        tol = np.maximum(mz * ppm * 1e-6, da)
        hit = (np.abs(mz[:, None, None] - ion[None]) <= tol[:, None, None]).any(-1)  # (P, K)
        out["plain"].append((it * hit.any(1)).sum() / it.sum())
        c = np.where(np.isnan(cost), np.inf, cost)
        for t in temps:
            w = np.where(hit, np.exp(-np.maximum(c, 0)[None, :] / t), 0.0).max(1)
            out[f"qm{t}"].append((it * w).sum() / it.sum())
    return {k: float(np.mean(v)) if v else np.nan for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("--max-heavy", type=int, default=16)
    ap.add_argument("--max-queries", type=int, default=15)
    ap.add_argument("--rivals", type=int, default=4)
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--temps", nargs="*", type=float, default=[5, 10, 20, 40, 80])
    args = ap.parse_args()

    w = pd.read_parquet(
        args.windows, columns=["qid", "split", "ik14", "formula", "sim", "is_answer"]
    )
    w = w[w.split == "np_holdout"]
    af = w[w.is_answer].groupby("qid").formula.first()
    w = w[w.formula == w.qid.map(af)].drop_duplicates(["qid", "ik14"])
    small = af[
        af.map(lambda f: "N" not in f and set(re.findall(r"[A-Z][a-z]?", f)) <= {"C", "H", "O"})
    ]
    small = small[small.map(heavy) <= args.max_heavy]
    sets = []
    for q in small.index:
        g = w[w.qid == q]
        if len(g) < 2:
            continue
        a, o = g[g.is_answer].head(1), g[~g.is_answer].nlargest(args.rivals, "sim")
        sets.append(pd.concat([a, o]))
    sets = sets[: args.max_queries]
    print(f"{len(sets)} queries (CHO, <= {args.max_heavy} heavy atoms, >= 1 rival)", flush=True)
    db = pq.read_table(args.db, columns=["ik14", "smiles"]).to_pandas().drop_duplicates("ik14")
    smi_of = db.set_index("ik14").smiles

    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    sd = Path("artifacts/splits")
    queries = {
        q.qid: q
        for q in build_queries(
            rows,
            pd.read_parquet(sd / "row_assign.parquet"),
            pd.read_parquet(sd / "structures.parquet"),
        )
    }
    lib = SpectralLibrary("artifacts/library")
    t0, res = time.time(), []
    for g in sets:
        q = queries[g.qid.iloc[0]]
        spectra = [lib.spectrum(r) for r in q.rows]
        pos = [a.endswith("+") for a in q.adducts]
        for ik, sim, ans in zip(g.ik14, g.sim, g.is_answer, strict=True):
            masses, cost = cleavages(smi_of[ik])
            sc = score(masses, cost, spectra, q.precursor_mz, pos, args.temps)
            res.append(
                {
                    "qid": q.qid,
                    "ik14": ik,
                    "is_answer": ans,
                    "sim": sim,
                    **sc,
                    "n_frag": len(masses),
                    "qm_ok": float(np.isfinite(cost).mean()),
                }
            )
        print(
            f"  {len(res)} molecules, {len(_E)} xTB energies, {time.time() - t0:.0f}s", flush=True
        )
    r = pd.DataFrame(res)
    cols = ["sim", "plain", *[f"qm{t}" for t in args.temps]]

    def rr(g, c):
        s = g[c].fillna(-1).to_numpy()
        return 1.0 / (1 + int((s > s[g.is_answer.to_numpy()].max()).sum()))

    m = pd.DataFrame([{c: rr(g, c) for c in cols} for _, g in r.groupby("qid")])
    print(f"\nMRR of the answer among its {1 + args.rivals} candidates ({len(m)} queries):")
    print(m.mean().round(3).to_string())
    print(f"fragments with a QM cost: {r.qm_ok.mean():.0%}")
    r.to_parquet("artifacts/cmp/qm_smoke.parquet", index=False)


if __name__ == "__main__":
    main()

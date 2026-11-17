"""GFN2-xTB proton affinities for cleavage fragments (track 4, QM labels; no runtime constraint).

    python scripts/xtb_pa.py --labels artifacts/proton/labels.parquet --n 5000 --workers 4 \
        --out artifacts/xtb/pa.parquet

For the ``--n`` most frequent fragments among the proton labels (both sides): cap the cut atom with
hydrogen (the fragment SMILES from Chem.MolFragmentToSmiles re-parses as a neutral molecule),
embed (ETKDG + MMFF), GFN2-xTB geometry optimisation (tblite + ASE) of the neutral and of every
protonated form (one extra proton on each N / O / S that can take it); proton affinity
PA = E(neutral) - min_site E(protonated) in kcal/mol (electronic energies, no thermal corrections:
enough for a scale). Checkpointed every 25 fragments (parts dir, resume by default). Output
columns: frag, n_sites, pa_kcal, best_site_symbol, e_neutral_ev, count (label frequency).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

EV_TO_KCAL = 23.0605


def protonated_forms(mol: Chem.Mol) -> list[tuple[int, Chem.Mol]]:
    """Add a proton at each N / O / S with a free valence slot; returns (atom idx, mol)."""
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() not in ("N", "O", "S") or a.GetFormalCharge() != 0:
            continue
        rw = Chem.RWMol(mol)
        b = rw.GetAtomWithIdx(a.GetIdx())
        b.SetFormalCharge(1)
        b.SetNumExplicitHs(b.GetTotalNumHs() + 1)
        b.SetNoImplicit(True)
        try:
            Chem.SanitizeMol(rw)
            out.append((a.GetIdx(), rw.GetMol()))
        except Exception:
            continue
    return out


def optimise_energy(mol: Chem.Mol, charge: int, steps: int = 250) -> float | None:
    from ase import Atoms
    from ase.optimize import LBFGS
    from tblite.ase import TBLite

    m = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(m, randomSeed=7) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m)
    except Exception:
        pass
    atoms = Atoms([a.GetSymbol() for a in m.GetAtoms()], positions=m.GetConformer().GetPositions())
    atoms.calc = TBLite(method="GFN2-xTB", charge=charge, verbosity=0)
    try:
        LBFGS(atoms, logfile=None).run(fmax=0.05, steps=steps)
        return float(atoms.get_potential_energy())
    except Exception:
        return None


def proton_affinity(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() > 40:
        return {
            "frag": smiles,
            "n_sites": 0,
            "pa_kcal": np.nan,
            "best_site_symbol": "",
            "e_neutral_ev": np.nan,
        }
    forms = protonated_forms(mol)
    if not forms:
        return {
            "frag": smiles,
            "n_sites": 0,
            "pa_kcal": np.nan,
            "best_site_symbol": "",
            "e_neutral_ev": np.nan,
        }
    e0 = optimise_energy(mol, 0)
    if e0 is None:
        return {
            "frag": smiles,
            "n_sites": len(forms),
            "pa_kcal": np.nan,
            "best_site_symbol": "",
            "e_neutral_ev": np.nan,
        }
    best, sym = None, ""
    for idx, pm in forms:
        e1 = optimise_energy(pm, 1)
        if e1 is None:
            continue
        pa = (e0 - e1) * EV_TO_KCAL
        if best is None or pa > best:
            best, sym = pa, mol.GetAtomWithIdx(idx).GetSymbol()
    return {
        "frag": smiles,
        "n_sites": len(forms),
        "pa_kcal": best if best is not None else np.nan,
        "best_site_symbol": sym,
        "e_neutral_ev": e0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="artifacts/proton/labels.parquet")
    ap.add_argument("--n", type=int, default=5000, help="most frequent fragments")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="artifacts/xtb/pa.parquet")
    ap.add_argument("--smoke", action="store_true", help="a few reference molecules only")
    args = ap.parse_args()
    t0 = time.time()
    if args.smoke:
        for s in ("CN", "O", "CC(N)=O", "c1ccncc1", "CC(=O)O", "c1ccccc1"):
            print(s, proton_affinity(s), flush=True)
        return
    lab = pd.read_parquet(args.labels, columns=["frag_a", "frag_b"])
    counts = pd.concat([lab.frag_a, lab.frag_b]).value_counts()
    frags = counts.head(args.n)
    out = Path(args.out)
    parts_dir = out.with_suffix(".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    prev = [pd.read_parquet(f) for f in sorted(parts_dir.glob("part-*.parquet"))]
    if prev:
        done = set(pd.concat(prev).frag)
        print(f"resume: {len(done)} fragments done", flush=True)
    todo = [f for f in frags.index if f not in done]
    print(
        f"{len(frags)} fragments cover {frags.sum() / counts.sum():.2f} of the label sides;"
        f" {len(todo)} to compute with {args.workers} workers",
        flush=True,
    )
    n_part = len(prev)
    with Pool(args.workers) as pool:
        batch = []
        for i, rec in enumerate(pool.imap_unordered(proton_affinity, todo, chunksize=2), 1):
            rec["count"] = int(frags[rec["frag"]])
            batch.append(rec)
            if i % 25 == 0 or i == len(todo):
                pd.DataFrame(batch).to_parquet(
                    parts_dir / f"part-{n_part:04d}.parquet", index=False
                )
                n_part += 1
                batch = []
                el = time.time() - t0
                print(f"  {i}/{len(todo)} ({el / i:.1f} s/fragment)", flush=True)
    df = pd.concat(
        [pd.read_parquet(f) for f in sorted(parts_dir.glob("part-*.parquet"))], ignore_index=True
    )
    df.to_parquet(out, index=False)
    ok = df.pa_kcal.notna()
    print(
        f"{len(df)} fragments, PA for {ok.sum()} ({ok.mean():.2f}); median PA"
        f" {df.pa_kcal.median():.1f} kcal/mol -> {out} ({time.time() - t0:.0f}s)"
    )
    json.dump({"n": len(df), "ok": int(ok.sum())}, open(out.with_suffix(".json"), "w"))


if __name__ == "__main__":
    main()

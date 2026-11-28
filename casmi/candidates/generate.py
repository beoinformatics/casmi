"""Analog-derived candidate generation (meta/analog_plan.md, Step 3).

A strong spectral analog whose neutral mass differs from the query's by a known biotransformation
shift (methylation, hydroxylation, glycosylation, dehydration, ...) is edited accordingly: every
RDKit reaction that realises the shift is applied at every matching site, the products are
filtered by exact mass (within ppm of the query) and deduplicated by metric InChIKey14. This is
the only route to a class-3 answer (structure absent from PubChem/COCONUT) and also recovers
class-2 answers that the mass window misses.

    gen = generate_candidates(analog_smiles, analog_sims, analog_masses, query_mass, ppm=10)

Shift table: name -> (mass delta of the product relative to the analog, reactions). Reactions are
written as reaction SMARTS; unmapped reactant atoms are deleted, unmapped product atoms added.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

from casmi import chem

RDLogger.DisableLog("rdApp.*")

# fragments as SMILES pieces used in several reactions
_HEXOSE = "C1OC(CO)C(O)C(O)C1O"
_PENTOSE = "C1OCC(O)C(O)C1O"
_DEOXYHEXOSE = "C1OC(C)C(O)C(O)C1O"
_GLUCURONIC = "C1OC(C(=O)O)C(O)C(O)C1O"

# (delta mass, [reaction SMARTS ...]); deltas are exact monoisotopic differences of the product
# formula minus the reactant formula
TRANSFORMS: dict[str, tuple[float, list[str]]] = {
    "+O (hydroxylation)": (
        15.994915,
        ["[C;H1,H2,H3;!$(C=O):1]>>[C:1]O", "[c;H1:1]>>[c:1]O", "[N;H0;X3;!$(N=*):1]>>[N+:1][O-]"],
    ),
    "-O (deoxygenation)": (-15.994915, ["[C;!$(C=O):1][OH]>>[C:1]", "[c:1][OH]>>[c:1]"]),
    "+CH2 (methylation)": (
        14.015650,
        ["[O;H1:1]>>[O:1]C", "[N;H1,H2;!$(N=*):1]>>[N:1]C", "[c;H1:1]>>[c:1]C"],
    ),
    "-CH2 (demethylation)": (
        -14.015650,
        ["[O:1][CH3]>>[O:1]", "[N:1][CH3]>>[N:1]", "[c:1][CH3]>>[c:1]"],
    ),
    "+C2H2O (acetylation)": (
        42.010565,
        ["[O;H1:1]>>[O:1]C(C)=O", "[N;H1,H2;!$(N=*):1]>>[N:1]C(C)=O"],
    ),
    "-C2H2O (deacetylation)": (-42.010565, ["[O:1]C(C)=O>>[O:1]", "[N:1]C(C)=O>>[N:1]"]),
    "+H2O (hydration/hydrolysis)": (
        18.010565,
        ["[C:1](=O)O[C;!$(C=O):2]>>[C:1](=O)O.[C:2]O", "[C:1]=[C:2]>>[C:1][C:2]O"],
    ),
    "-H2O (dehydration)": (
        -18.010565,
        ["[C;H1,H2,H3:1][C:2][OH]>>[C:1]=[C:2]", "[C:1](=O)[OH].[O;H1:2]>>[C:1](=O)[O:2]"],
    ),
    "+H2 (reduction)": (2.015650, ["[C:1]=[C:2]>>[C:1][C:2]", "[C:1]=[O:2]>>[C:1][O:2]"]),
    "-H2 (oxidation)": (
        -2.015650,
        ["[C;H1,H2,H3:1][C;H1,H2,H3:2]>>[C:1]=[C:2]", "[C;H1,H2:1][OH]>>[C:1]=O"],
    ),
    "+CO2 (carboxylation)": (43.989829, ["[c;H1:1]>>[c:1]C(=O)O"]),
    "-CO2 (decarboxylation)": (-43.989829, ["[#6:1]C(=O)[OH]>>[#6:1]"]),
    "+C6H10O5 (hexosylation)": (162.052824, [f"[O;H1:1]>>[O:1]{_HEXOSE}"]),
    "-C6H10O5 (dehexosylation)": (-162.052824, [f"[O:1]{_HEXOSE}>>[O:1]"]),
    "+C5H8O4 (pentosylation)": (132.042259, [f"[O;H1:1]>>[O:1]{_PENTOSE}"]),
    "-C5H8O4 (depentosylation)": (-132.042259, [f"[O:1]{_PENTOSE}>>[O:1]"]),
    "+C6H10O4 (deoxyhexosylation)": (146.057909, [f"[O;H1:1]>>[O:1]{_DEOXYHEXOSE}"]),
    "-C6H10O4 (dedeoxyhexosylation)": (-146.057909, [f"[O:1]{_DEOXYHEXOSE}>>[O:1]"]),
    "+C6H8O6 (glucuronidation)": (176.032088, [f"[O;H1:1]>>[O:1]{_GLUCURONIC}"]),
    "-C6H8O6 (deglucuronidation)": (-176.032088, [f"[O:1]{_GLUCURONIC}>>[O:1]"]),
    "+SO3 (sulfation)": (79.956815, ["[O;H1:1]>>[O:1]S(=O)(=O)O"]),
    "-SO3 (desulfation)": (-79.956815, ["[O:1]S(=O)(=O)[OH]>>[O:1]"]),
    "+HPO3 (phosphorylation)": (79.966331, ["[O;H1:1]>>[O:1]P(=O)(O)O"]),
    "-HPO3 (dephosphorylation)": (-79.966331, ["[O:1]P(=O)([OH])[OH]>>[O:1]"]),
    "+C5H8 (prenylation)": (68.062600, ["[c;H1:1]>>[c:1]CC=C(C)C", "[O;H1:1]>>[O:1]CC=C(C)C"]),
    "-C5H8 (deprenylation)": (-68.062600, ["[c:1]CC=C(C)C>>[c:1]", "[O:1]CC=C(C)C>>[O:1]"]),
    "+C2H4 (ethylation)": (28.031300, ["[O;H1:1]>>[O:1]CC", "[N;H1,H2;!$(N=*):1]>>[N:1]CC"]),
    "+O2 (dihydroxylation)": (31.989829, ["[C;H1,H2:1][C;H1,H2:2]>>[C:1](O)[C:2]O"]),
    "+C9H6O2 (coumaroylation)": (146.036779, ["[O;H1:1]>>[O:1]C(=O)C=Cc1ccc(O)cc1"]),
    "+C8H6O3 (galloylation)": (152.010959, ["[O;H1:1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1"]),
    "+C2H2O2 (glycolation)": (58.005479, ["[O;H1:1]>>[O:1]C(=O)CO"]),
    "+CH2O (hydroxymethylation)": (30.010565, ["[c;H1:1]>>[c:1]CO"]),
    "+Cl (chlorination)": (33.961028, ["[c;H1:1]>>[c:1]Cl"]),
    # reverses of the one-way additions above (2026-11-26): removing an existing group has
    # few sites, so these are the cheap direction
    "-C2H4 (deethylation)": (-28.031300, ["[O:1][CH2][CH3]>>[O:1]", "[N:1][CH2][CH3]>>[N:1]"]),
    "-O2 (dedihydroxylation)": (-31.989829, ["[C:1]([OH])[C:2][OH]>>[C:1][C:2]"]),
    "-C9H6O2 (decoumaroylation)": (-146.036779, ["[O:1]C(=O)C=Cc1ccc([OH])cc1>>[O:1]"]),
    "-C8H6O3 (degalloylation)": (-152.010959, ["[O:1]C(=O)c1cc([OH])c([OH])c([OH])c1>>[O:1]"]),
    "-C2H2O2 (deglycolation)": (-58.005479, ["[O:1]C(=O)[CH2][OH]>>[O:1]"]),
    "-CH2O (dehydroxymethylation)": (-30.010565, ["[c:1][CH2][OH]>>[c:1]"]),
    "-Cl (dechlorination)": (-33.961028, ["[c:1]Cl>>[c:1]"]),
}


@dataclass(frozen=True)
class GenerateConfig:
    ppm: float = 10.0  # product mass must match the query mass within this
    shift_tol_da: float = 0.01  # analog mass difference must match a transform within this
    min_sim: float = 0.5  # analogs weaker than this generate nothing
    max_analogs: int = 10
    max_products_per_analog: int = 60
    max_total: int = 200


@cache
def _reactions(name: str) -> list:
    return [AllChem.ReactionFromSmarts(s) for s in TRANSFORMS[name][1]]


def matching_transforms(delta: float, tol_da: float) -> list[str]:
    """Transform names whose mass delta matches ``delta`` (= query mass - analog mass)."""
    return [k for k, (d, _) in TRANSFORMS.items() if abs(d - delta) <= tol_da]


def apply_transform(mol: Chem.Mol, name: str, max_products: int) -> list[Chem.Mol]:
    """Every distinct, sanitisable product of the transform's reactions at every site."""
    out, seen = [], set()
    for rxn in _reactions(name):
        n_react = rxn.GetNumReactantTemplates()
        reactants = (mol,) * n_react
        try:
            product_sets = rxn.RunReactants(reactants)
        except Exception:
            continue
        for prods in product_sets:
            for p in prods:
                try:
                    Chem.SanitizeMol(p)
                except Exception:
                    continue
                smi = Chem.MolToSmiles(p)
                if smi in seen or "." in smi:
                    continue
                seen.add(smi)
                out.append(p)
                if len(out) >= max_products:
                    return out
    return out


def generate_candidates(
    analog_smiles,
    analog_sims,
    analog_masses,
    query_mass: float,
    cfg: GenerateConfig = GenerateConfig(),
) -> pd.DataFrame:
    """Columns: smiles, ik14 (metric InChIKey14), formula, mass, an_source (analog SMILES),
    an_shift (transform name), an_sim (analog similarity). Empty frame when nothing matches."""
    rows: list[dict] = []
    seen: set[str] = set()
    tol_mass = query_mass * cfg.ppm * 1e-6
    order = np.argsort(-np.asarray(analog_sims, float), kind="stable")[: cfg.max_analogs]
    for i in order:
        sim = float(analog_sims[i])
        if sim < cfg.min_sim:
            break
        smi, am = analog_smiles[i], float(analog_masses[i])
        names = matching_transforms(query_mass - am, cfg.shift_tol_da)
        if not names:
            continue
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        for name in names:
            for p in apply_transform(mol, name, cfg.max_products_per_analog):
                mass = Descriptors.ExactMolWt(p)
                if abs(mass - query_mass) > tol_mass:
                    continue
                psmi = Chem.MolToSmiles(p)
                ik = chem.inchikey14(psmi)
                if not ik or ik in seen:
                    continue
                seen.add(ik)
                rows.append(
                    {
                        "smiles": psmi,
                        "ik14": ik,
                        "formula": chem.formula(p),
                        "mass": mass,
                        "an_source": smi,
                        "an_shift": name,
                        "an_sim": sim,
                    }
                )
                if len(rows) >= cfg.max_total:
                    return pd.DataFrame(rows)
    cols = ["smiles", "ik14", "formula", "mass", "an_source", "an_shift", "an_sim"]
    return pd.DataFrame(rows, columns=cols)


__all__ = [
    "TRANSFORMS",
    "GenerateConfig",
    "apply_transform",
    "generate_candidates",
    "matching_transforms",
]

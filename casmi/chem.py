"""Chemistry utilities: adduct masses, neutral mass, formulas, InChIKey14.

Adduct offsets are *derived* from element monoisotopic masses (RDKit periodic table) and the
electron mass, by parsing the adduct string, e.g. ``[M+CH2O2-H]-`` or ``[2M+Na]+``. Nothing is
hard-coded, so every adduct spelling in train that follows the bracket convention works.

ion m/z = (n_M * M + sum(signed group masses) - z * m_e) / |z|
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache, lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ELECTRON_MASS = 0.000548579909  # CODATA 2018, Da
_PT = Chem.GetPeriodicTable()

# The 10 adducts in the test set (AGENTS.md §1). Spelling matches train `adduct` column.
TEST_ADDUCTS = (
    "[M+H]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)

_ADDUCT_RE = re.compile(r"^\[(\d*)M((?:[+-][^+\-\]]+)*)\](\d*)([+-])$")
_GROUP_RE = re.compile(r"([+-])([^+-]+)")
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


@cache
def element_mass(symbol: str) -> float:
    """Monoisotopic mass of the most abundant isotope."""
    try:
        return _PT.GetMostCommonIsotopeMass(symbol)
    except RuntimeError as e:
        raise ValueError(f"unknown element {symbol!r}") from e


@cache
def formula_mass(formula: str) -> float:
    """Monoisotopic mass of a neutral formula like ``CH2O2`` (no charges, no brackets)."""
    pos = 0
    mass = 0.0
    for m in _ELEM_RE.finditer(formula):
        if m.start() != pos:
            raise ValueError(f"cannot parse formula {formula!r}")
        mass += element_mass(m.group(1)) * (int(m.group(2)) if m.group(2) else 1)
        pos = m.end()
    if pos != len(formula) or pos == 0:
        raise ValueError(f"cannot parse formula {formula!r}")
    return mass


@dataclass(frozen=True)
class Adduct:
    name: str
    n_mol: int  # multimer count (2 for [2M+H]+)
    charge: int  # signed
    delta: float  # mass added to n_mol*M before removing/adding electrons

    @property
    def offset(self) -> float:
        """For n_mol=1, |z|=1: ion m/z = M + offset."""
        return self.delta - self.charge * ELECTRON_MASS


@cache
def parse_adduct(name: str) -> Adduct:
    m = _ADDUCT_RE.match(name.strip())
    if not m:
        raise ValueError(f"unrecognised adduct {name!r}")
    n_mol = int(m.group(1)) if m.group(1) else 1
    z = (int(m.group(3)) if m.group(3) else 1) * (1 if m.group(4) == "+" else -1)
    delta = 0.0
    for sign, group in _GROUP_RE.findall(m.group(2)):
        cm = re.match(r"^(\d*)(.+)$", group)
        count = int(cm.group(1)) if cm.group(1) else 1
        delta += (1 if sign == "+" else -1) * count * formula_mass(cm.group(2))
    return Adduct(name=name, n_mol=n_mol, charge=z, delta=delta)


def ion_mz(neutral_mass: float, adduct: str) -> float:
    a = parse_adduct(adduct)
    return (a.n_mol * neutral_mass + a.delta - a.charge * ELECTRON_MASS) / abs(a.charge)


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    a = parse_adduct(adduct)
    return (precursor_mz * abs(a.charge) - a.delta + a.charge * ELECTRON_MASS) / a.n_mol


def adduct_from_mass(precursor_mz: float, neutral: float, tol: float = 0.01) -> str | None:
    """The test adduct whose neutral mass matches ``precursor_mz`` within ``tol`` Da (first in
    TEST_ADDUCTS order), else None. For caches that keep only the polarity."""
    for a in TEST_ADDUCTS:
        if abs(neutral_mass(precursor_mz, a) - neutral) < tol:
            return a
    return None


def ppm_error(observed: float, theoretical: float) -> float:
    return (observed - theoretical) / theoretical * 1e6


def _mol(smiles_or_mol) -> Chem.Mol | None:
    if isinstance(smiles_or_mol, Chem.Mol):
        return smiles_or_mol
    if not smiles_or_mol or not isinstance(smiles_or_mol, str):
        return None
    return Chem.MolFromSmiles(smiles_or_mol)


def monoisotopic_mass(smiles_or_mol) -> float | None:
    """Exact mass of the molecule as written (RDKit ExactMolWt)."""
    mol = _mol(smiles_or_mol)
    return None if mol is None else Descriptors.ExactMolWt(mol)


def formula(smiles_or_mol) -> str | None:
    mol = _mol(smiles_or_mol)
    return None if mol is None else rdMolDescriptors.CalcMolFormula(mol)


_TAUT = None


def _tautomer_enumerator():
    global _TAUT
    if _TAUT is None:
        _TAUT = rdMolStandardize.TautomerEnumerator()
    return _TAUT


@lru_cache(maxsize=1_000_000)
def inchikey14(smiles: str) -> str | None:
    """InChIKey14 exactly as the official metric computes it; None if unparsable.

    Mirrors `canonicalize_smiles_to_ik14` in metric/casmi-mean-reciprocal-rank: parse, strip
    stereochemistry *before* tautomer canonicalisation (a stereocentre can pin a double bond and
    change the canonical tautomer), canonicalise, take the first 14 InChIKey characters.
    """
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        mol = _tautomer_enumerator().Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=1_000_000)
def heavy_atom_composition(smiles: str) -> tuple | None:
    """Heavy-atom element counts (charge ignored), as in the official metric's cheap gate."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))

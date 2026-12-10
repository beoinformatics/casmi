"""A molecule's "answer sheet": its pieces and one-cut containments, in mass units (8 Dec 2026).

The sheet is the molecule written in the spectrum's language. Pieces come from bond cuts
(casmi.fragment.enumerate_fragments: acyclic bonds, ring bonds in same-ring pairs; depth <= 2).
A piece is identified by its heavy-atom composition (H-agnostic, "C6O5"), so the +-2 H
rearrangements of the instrument are absorbed. Cells:

  diagonal   (p, p)   the molecule contains a piece with composition p
  off-diag   (p, q)   piece p becomes piece q by one more cut (the loss is p - q)

The whole molecule is a piece too (depth 0), so (whole, q) are the neutral losses of the
precursor. Pieces below ``min_heavy`` atoms or ``min_mass`` Da are dropped (peaks below ~50 Da
are not recorded). Composition strings are a closed alphabet of element counts, so a model can
embed an unseen composition from its counts and mass (no vocabulary).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from casmi.fragment import FragmentConfig, enumerate_fragments

ELEMENTS = ("C", "N", "O", "P", "S", "F", "Cl", "Br", "I")
_EL_INDEX = {e: i for i, e in enumerate(ELEMENTS)}
_MASS = {"C": 12.0, "N": 14.003074, "O": 15.994915, "P": 30.973762, "S": 31.972071,
         "F": 18.998403, "Cl": 34.968853, "Br": 78.918337, "I": 126.904473}  # fmt: skip


@dataclass(frozen=True)
class SheetConfig:
    max_depth: int = 2
    min_heavy: int = 2
    min_mass: float = 50.0  # heavy-atom mass (no H)
    max_pieces: int = 300  # keep by depth, then by mass descending
    max_pairs: int = 800  # whole -> piece first, then by parent depth, parent mass, child mass
    max_heavy_atoms: int = 80
    max_fragments: int = 2000  # enumeration cap (pieces are capped at max_pieces anyway)
    # v2 (8 Dec): pieces carry their H count as bonded in the molecule (sum of the atoms' H), so a
    # piece sits at its real neutral mass ("C6H11O5"); the instrument's +-H shifts are learned
    with_h: bool = False


@dataclass(frozen=True)
class Sheet:
    pieces: list[str]  # composition strings, pieces[0] is the whole molecule
    counts: np.ndarray  # (P, len(ELEMENTS)) int16 element counts
    mass: np.ndarray  # (P,) heavy-atom mass (+ H mass with SheetConfig.with_h)
    depth: np.ndarray  # (P,) minimum number of cuts
    pairs: np.ndarray  # (E, 2) int32 indices (parent, child): child = parent minus one cut
    h: np.ndarray | None = None  # (P,) H counts (with_h only)


def _elem_index(mol: Chem.Mol) -> np.ndarray:
    return np.array([_EL_INDEX.get(a.GetSymbol(), -1) for a in mol.GetAtoms()], dtype=np.int64)


_EL_MASS = np.array([_MASS[e] for e in ELEMENTS])


def composition(mol: Chem.Mol, atoms) -> tuple[str, np.ndarray, float]:
    """Composition string, element counts and heavy-atom mass of an atom subset."""
    counts, mass = _counts(_elem_index(mol), np.fromiter(atoms, dtype=np.int64))
    if counts is None:
        return "", np.zeros(len(ELEMENTS), np.int16), 0.0
    return _name(counts), counts, mass


def _counts(elem: np.ndarray, atoms: np.ndarray):
    e = elem[atoms]
    if (e < 0).any():
        return None, 0.0
    counts = np.bincount(e, minlength=len(ELEMENTS)).astype(np.int16)
    return counts, float(counts @ _EL_MASS)


def _name(counts: np.ndarray, h: int | None = None) -> str:
    s = "".join(f"{el}{int(c)}" for el, c in zip(ELEMENTS, counts, strict=True) if c)
    if h is None:
        return s
    # Hill-like order: C first, then H, then the rest
    head = f"C{int(counts[0])}" if counts[0] else ""
    return head + (f"H{h}" if h else "") + s[len(head) :]


M_H_ATOM = 1.00782503


def sheet(mol: Chem.Mol, cfg: SheetConfig = SheetConfig()) -> Sheet | None:
    fr = enumerate_fragments(mol, FragmentConfig(max_depth=cfg.max_depth,
                                                 max_heavy_atoms=cfg.max_heavy_atoms,
                                                 max_fragments=cfg.max_fragments))  # fmt: skip
    if fr is None:
        return None
    elem = _elem_index(mol)
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int64)
    # one row per composition (several atom subsets may share one); keep its minimum depth and
    # the atom subsets (as bit masks) at that depth
    by_name: dict[str, dict] = {}
    for atoms, d in zip(fr.atoms, fr.depth, strict=True):
        if d > 0 and len(atoms) < cfg.min_heavy:
            continue
        idx = np.fromiter(atoms, dtype=np.int64, count=len(atoms))
        counts, mass = _counts(elem, idx)
        if counts is None or (d > 0 and mass < cfg.min_mass):
            continue
        h = int(hs[idx].sum()) if cfg.with_h else None
        name = _name(counts, h)
        if cfg.with_h:
            mass += h * M_H_ATOM
        bits = sum(1 << int(i) for i in atoms)
        row = by_name.get(name)
        if row is None or d < row["depth"]:
            by_name[name] = {"counts": counts, "mass": mass, "depth": int(d), "sets": [bits],
                             "h": h or 0}  # fmt: skip
        elif d == row["depth"]:
            row["sets"].append(bits)
    whole = next(iter(by_name))  # depth 0 is enumerated first
    names = sorted(by_name, key=lambda n: (by_name[n]["depth"], -by_name[n]["mass"]))
    names = [whole] + [n for n in names if n != whole][: cfg.max_pieces - 1]
    index = {n: i for i, n in enumerate(names)}
    by_depth: dict[int, list[str]] = {}
    for n in names:
        by_depth.setdefault(by_name[n]["depth"], []).append(n)
    # containment by one cut: a child's atom set is a strict subset of a parent's (one depth up)
    pairs = set()
    for child in names:
        dc = by_name[child]["depth"]
        if dc == 0:
            continue
        child_sets = by_name[child]["sets"]
        for parent in by_depth.get(dc - 1, ()):
            if any((cs & ~ps) == 0 for ps in by_name[parent]["sets"] for cs in child_sets):
                pairs.add((index[parent], index[child]))
    mass = np.array([by_name[n]["mass"] for n in names])
    depth = np.array([by_name[n]["depth"] for n in names], dtype=np.int8)
    kept = sorted(pairs, key=lambda e: (int(depth[e[0]]), -mass[e[0]], -mass[e[1]]))[
        : cfg.max_pairs
    ]
    return Sheet(
        pieces=names,
        counts=np.stack([by_name[n]["counts"] for n in names]),
        mass=mass,
        depth=depth,
        pairs=np.array(sorted(kept), dtype=np.int32).reshape(-1, 2),
        h=np.array([by_name[n]["h"] for n in names], dtype=np.int16) if cfg.with_h else None,
    )


def sheet_from_smiles(smiles: str, cfg: SheetConfig = SheetConfig()) -> Sheet | None:
    mol = Chem.MolFromSmiles(smiles)
    return sheet(mol, cfg) if mol is not None else None


def cells(s: Sheet) -> frozenset[tuple[str, str]]:
    """The sheet as a set of (piece, piece) cells; diagonal cells are (p, p)."""
    diag = {(p, p) for p in s.pieces}
    off = {(s.pieces[i], s.pieces[j]) for i, j in s.pairs}
    return frozenset(diag | off)


# ---- v3 (8 Dec): molecule-aware sheets ----------------------------------------------------------
# Each piece keeps the atom set it was cut from (the most probable one when several atom subsets
# share a composition), and the cap keeps the most probable pieces by a bond-barrier table (the
# Dcut family's, casmi.bondtable.BarrierTable): log w(piece) = sum over its boundary bonds of
# log p_b at the default energy (ring bonds sqrt(p), as in peakatom.select_fragments). A model can
# then pool the candidate's GNN atom states over each piece (positional isomers no longer tie).

X_DEFAULT = 12.8  # energy per mode (meV) when the CE is unknown (as casmi.models.peakatom)


@dataclass(frozen=True)
class Sheet3:
    pieces: list[str]  # composition strings with H, pieces[0] = whole molecule
    counts: np.ndarray  # (P, 9) heavy-atom element counts
    h: np.ndarray  # (P,) H counts
    mass: np.ndarray  # (P,) neutral mass incl. H
    depth: np.ndarray  # (P,) minimum number of cuts
    logw: np.ndarray  # (P,) log probability of forming (logsumexp over its atom subsets), 0 for whole
    atoms: np.ndarray  # (P, 2) uint64 bit mask of the representative atom subset (atoms 0..127)
    pairs: np.ndarray  # (E, 2) int32 (parent, child) indices


def _mask2(bits: int) -> tuple[int, int]:
    return bits & 0xFFFFFFFFFFFFFFFF, (bits >> 64) & 0xFFFFFFFFFFFFFFFF


def sheet3(mol: Chem.Mol, bar, cfg: SheetConfig = SheetConfig(with_h=True)) -> Sheet3 | None:
    fr = enumerate_fragments(mol, FragmentConfig(max_depth=cfg.max_depth,
                                                 max_heavy_atoms=cfg.max_heavy_atoms,
                                                 max_fragments=cfg.max_fragments))  # fmt: skip
    if fr is None:
        return None
    n = mol.GetNumAtoms()
    elem = _elem_index(mol)
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int64)
    bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()], np.int64)
    lp = (np.log(np.clip(bar.bond_p(mol, X_DEFAULT), 1e-4, 1 - 1e-4)) if len(bonds)
          else np.zeros(0))  # fmt: skip
    mem = np.zeros((len(fr.atoms), n), bool)
    for i, a in enumerate(fr.atoms):
        mem[i, list(a)] = True
    logw_all = ((mem[:, bonds[:, 0]] ^ mem[:, bonds[:, 1]]).astype(np.float64) @ lp
                if len(bonds) else np.zeros(len(fr.atoms)))  # fmt: skip
    by_name: dict[str, dict] = {}
    for k, (atoms, d) in enumerate(zip(fr.atoms, fr.depth, strict=True)):
        if d > 0 and len(atoms) < cfg.min_heavy:
            continue
        idx = np.fromiter(atoms, dtype=np.int64, count=len(atoms))
        counts, mass = _counts(elem, idx)
        if counts is None or (d > 0 and mass < cfg.min_mass):
            continue
        h = int(hs[idx].sum())
        name = _name(counts, h)
        bits = sum(1 << int(i) for i in atoms)
        lw = 0.0 if d == 0 else float(logw_all[k])
        row = by_name.get(name)
        if row is None:
            by_name[name] = {"counts": counts, "h": h, "mass": mass + h * M_H_ATOM, "depth": int(d),
                             "sets": [bits], "lws": [lw], "best": (lw, bits)}  # fmt: skip
        else:
            row["sets"].append(bits)
            row["lws"].append(lw)
            row["depth"] = min(row["depth"], int(d))
            if lw > row["best"][0]:
                row["best"] = (lw, bits)
    whole = next(iter(by_name))
    for row in by_name.values():
        lws = np.array(row["lws"])
        row["logw"] = float(lws.max() + np.log(np.exp(lws - lws.max()).sum()))
    by_name[whole]["logw"] = 0.0
    names = sorted((x for x in by_name if x != whole), key=lambda x: -by_name[x]["logw"])
    names = [whole] + names[: cfg.max_pieces - 1]
    index = {x: i for i, x in enumerate(names)}
    # one-cut containment: some atom subset of the child is a strict subset of some subset of the
    # parent with exactly one more cut (depth parent = depth child - 1 among their subsets)
    pairs = set()
    for child in names[1:]:
        cs_list = by_name[child]["sets"]
        for parent in names:
            if parent == child or by_name[parent]["mass"] <= by_name[child]["mass"]:
                continue
            if by_name[parent]["depth"] >= by_name[child]["depth"] and parent != whole:
                continue
            if any((cs & ~ps) == 0 and cs != ps for ps in by_name[parent]["sets"] for cs in cs_list):
                pairs.add((index[parent], index[child]))
    lw = np.array([by_name[x]["logw"] for x in names])
    kept = sorted(pairs, key=lambda e: -(lw[e[0]] + lw[e[1]]))[: cfg.max_pairs]
    return Sheet3(
        pieces=names,
        counts=np.stack([by_name[x]["counts"] for x in names]),
        h=np.array([by_name[x]["h"] for x in names], dtype=np.int16),
        mass=np.array([by_name[x]["mass"] for x in names]),
        depth=np.array([by_name[x]["depth"] for x in names], dtype=np.int8),
        logw=lw.astype(np.float32),
        atoms=np.array([_mask2(by_name[x]["best"][1]) for x in names], dtype=np.uint64),
        pairs=np.array(sorted(kept), dtype=np.int32).reshape(-1, 2),
    )


class BondGNNProb:
    """Bond-GNN cleavage probabilities (casmi.models.bondgnn, e.g. bondgnn_v1; trained on
    family-honest spectra) with the BarrierTable interface bond_p(mol, x) used by sheet3. The
    molecule must carry its source SMILES in the "_casmi_smiles" property (atom and bond order of
    bond_graph(smiles) = Chem.MolFromSmiles(smiles)). Ring bonds keep the GNN's q_b (a ring opening
    weighs q_i q_j). Falls back to ``fallback`` (a BarrierTable) when the GNN declines."""

    def __init__(self, path: str, fallback=None):
        import torch

        from casmi.models.bondgnn import BondGNNScorer

        torch.set_num_threads(1)
        self.gnn = BondGNNScorer(path, cache_size=16)
        self.fallback = fallback

    def bond_p(self, mol: Chem.Mol, x: float) -> np.ndarray:
        smi = mol.GetProp("_casmi_smiles") if mol.HasProp("_casmi_smiles") else None
        p = self.gnn.bond_p(smi, x) if smi else None
        if p is None or len(p) != mol.GetNumBonds():
            return self.fallback.bond_p(mol, x)
        return np.asarray(p, float)

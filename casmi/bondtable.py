"""Bond-cleavage propensity table: how often does cutting a bond of this kind show in a spectrum?

User design (2026-11-20): a probability per bond, keyed by its local chemistry, at increasing
detail with backoff to the coarser level when a key is rare:

  L0  bond order / aromatic flag, ring flag, the two elements (sorted)
  L1  + per side: aromatic, degree, H count
  L2  + per side: the side atom's other bonds (neighbour element and bond order, sorted)

Counts come from training spectra (scripts/build_bond_table.py): for every single-cleavage
event (a bridge bond, or a ring opened by two bonds of the same ring), "observed" when an ion
of either piece matches a peak >= 1 % of the base peak. Bridge bonds and ring bonds are counted
separately (a ring bond's count comes from the ring-opening events it takes part in).

Fragment weight in the count model = product over the fragment's boundary bonds (bonds with one
end inside) of p_b, with p_b = rate for a bridge bond and sqrt(rate) for a ring bond, so a ring
opened by two bonds weighs the geometric mean of their rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem

LEVELS = ("L0", "L1", "L2")
M_N2 = 28.0061
# energy per vibrational degree of freedom (meV): log-spaced bin edges; bin -1 = CE unknown
X_EDGES = (2, 4, 6, 8, 11, 15, 20, 27, 36, 50, 70)


def energy_per_dof(ce_ev: float, precursor_mz: float, n_atoms: int) -> float:
    """Centre-of-mass collision energy (N2 gas) spread over the ion's 3N - 6 vibrational modes,
    in meV; NaN when the CE is unknown."""
    if not np.isfinite(ce_ev) or ce_ev <= 0:
        return np.nan
    e_com = ce_ev * M_N2 / (M_N2 + precursor_mz)
    return 1000.0 * e_com / max(3 * n_atoms - 6, 1)


def x_bin(x: float) -> int:
    return -1 if not np.isfinite(x) else int(np.searchsorted(X_EDGES, x))


PRIOR_N = 20.0  # backoff strength (pseudo-counts towards the coarser level)


def _order(b: Chem.Bond) -> str:
    return "a" if b.GetIsAromatic() else str(int(b.GetBondTypeAsDouble()))


def _side(a: Chem.Atom, other: int, level: int) -> str:
    s = a.GetSymbol()
    if level >= 1:
        s += f"{'a' if a.GetIsAromatic() else ''}{a.GetDegree()}h{a.GetTotalNumHs()}"
    if level >= 2:
        nb = sorted(
            f"{_order(b)}{b.GetOtherAtom(a).GetSymbol()}"
            for b in a.GetBonds()
            if b.GetOtherAtomIdx(a.GetIdx()) != other
        )
        s += "(" + ",".join(nb) + ")"
    return s


def bond_keys(mol: Chem.Mol) -> list[tuple[str, str, str]]:
    """(L0, L1, L2) key per bond, in bond-index order."""
    out = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        head = f"{_order(b)}{'r' if b.IsInRing() else ''}"
        keys = []
        for lv in range(3):
            s = sorted([_side(u, v.GetIdx(), lv), _side(v, u.GetIdx(), lv)])
            keys.append(f"{head}:{s[0]}|{s[1]}")
        out.append(tuple(keys))
    return out


class BondTable:
    """Backed-off observed rates per (kind, key); kind 'bridge' or 'ring'."""

    def __init__(self, path: str):
        t = pd.read_parquet(path)  # kind, level, key, x_bin, n, k
        t = t.groupby(["kind", "level", "key"], as_index=False)[["n", "k"]].sum()
        self.base = {
            kind: float(g[g.level == "L0"].k.sum() / max(g[g.level == "L0"].n.sum(), 1))
            for kind, g in t.groupby("kind")
        }
        self.nk = {(r.kind, r.level, r.key): (r.n, r.k) for r in t.itertuples()}

    def rate(self, kind: str, keys: tuple[str, str, str]) -> float:
        p = self.base.get(kind, 0.3)
        for lv, key in zip(LEVELS, keys, strict=True):
            n, k = self.nk.get((kind, lv, key), (0, 0))
            p = (k + PRIOR_N * p) / (n + PRIOR_N)
        return p

    def bond_p(self, mol: Chem.Mol) -> np.ndarray:
        """p_b per bond: rate (bridge) or sqrt(rate) (ring bond)."""
        ks = bond_keys(mol)
        return np.array(
            [
                np.sqrt(self.rate("ring", k)) if b.IsInRing() else self.rate("bridge", k)
                for b, k in zip(mol.GetBonds(), ks, strict=True)
            ]
        )


class BarrierTable:
    """Energy-resolved p_b from fitted barriers (scripts/fit_bond_barriers.py): the cleavage
    part s_b (1 - exp(-A exp(-E_b / x))) without the chance floor, at the deepest key level
    fitted; ring bonds take the square root as in BondTable."""

    def __init__(self, path: str = "artifacts/cleave/bond_barriers"):
        import json

        r = pd.read_parquet(path + ".parquet")
        with open(path + ".json") as f:
            self.glob = json.load(f)
        self.fit = {(x.kind, x.level, x.key): (x.E, x.s) for x in r.itertuples()}
        self.default = {k: (float(g.E.median()), float(g.s.median())) for k, g in r.groupby("kind")}

    def params(self, kind: str, keys: tuple[str, str, str]) -> tuple[float, float]:
        for lv, key in reversed(list(zip(LEVELS, keys, strict=True))):
            if (kind, lv, key) in self.fit:
                return self.fit[(kind, lv, key)]
        return self.default[kind]

    def bond_p(self, mol: Chem.Mol, x: float) -> np.ndarray:
        ks = bond_keys(mol)
        out = []
        for b, k in zip(mol.GetBonds(), ks, strict=True):
            kind = "ring" if b.IsInRing() else "bridge"
            e, s = self.params(kind, k)
            p = s * (1 - np.exp(-np.exp(self.glob[kind]["log_a"] - e / x)))
            out.append(np.sqrt(p) if kind == "ring" else p)
        return np.array(out)


def bond_rates(bt: "BarrierTable", mol: Chem.Mol, x: float) -> np.ndarray:
    """Per-bond cleavage rate k_b(x) = A exp(-E_b / x) (per observation window, no plateau);
    for ring bonds the rate fitted on ring-opening events."""
    out = []
    for b, k in zip(mol.GetBonds(), bond_keys(mol), strict=True):
        kind = "ring" if b.IsInRing() else "bridge"
        e, _ = bt.params(kind, k)
        out.append(np.exp(bt.glob[kind]["log_a"] - e / x))
    return np.array(out)

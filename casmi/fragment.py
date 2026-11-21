"""Structure-level peak explanation: an in-silico fragmenter in the spirit of MetFrag.

The candidate's heavy-atom graph is fragmented by bond cleavages: every bridge (acyclic) bond
splits a fragment in two; ring bonds are cleaved in pairs within the same ring so that rings
open. Fragments up to ``max_depth`` cleavage steps are enumerated (a ring opening counts as one
step). Each fragment's neutral formula mass, allowing a hydrogen rearrangement of
``h_shift`` (−2..+2 H, as MetFrag), plus the adduct's ion shifts (protonation / deprotonation,
radical, adduct cation) is matched to the spectrum's peaks within tolerance.

Scores (per spectrum, then averaged over a molecule's spectra):
  share      explained share of preprocessed intensity
  share_w    the same, each peak weighted by 1 / (1 + cleavage depth of its simplest fragment)
  n_frac     fraction of peaks explained

Unlike the formula-level scorer (casmi/formula.py) this distinguishes isomers: two structures
with the same formula explain different peaks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem

from casmi import chem
from casmi.formula import M_H, _ion_shifts


@dataclass(frozen=True)
class FragmentConfig:
    max_depth: int = 2
    h_shift: int = 2  # allow -h..+h hydrogens relative to the fragment's own H count
    ppm: float = 15.0
    min_da: float = 0.003
    precursor_gap: float = 0.5
    max_fragments: int = 6000  # safety cap for large polycyclic molecules
    max_heavy_atoms: int = 80  # skip (score nan) above this


@dataclass(frozen=True)
class Fragments:
    masses: np.ndarray  # (K,) neutral monoisotopic mass of each fragment (own H count)
    depth: np.ndarray  # (K,) number of cleavage steps
    partner: np.ndarray  # (K,) index of the complementary half of a depth-1 split, else -1
    atoms: tuple[frozenset[int], ...]  # (K,) heavy-atom indices of each fragment
    n_heavy: int


def _components(nodes: frozenset[int], adj: dict[int, set[int]], removed: set[tuple[int, int]]):
    """Connected components of the induced subgraph on ``nodes`` without the ``removed`` bonds."""
    seen: set[int] = set()
    comps = []
    for s in nodes:
        if s in seen:
            continue
        comp = {s}
        dq = deque([s])
        seen.add(s)
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if v in nodes and v not in seen and (min(u, v), max(u, v)) not in removed:
                    seen.add(v)
                    comp.add(v)
                    dq.append(v)
        comps.append(frozenset(comp))
    return comps


def enumerate_fragments(mol: Chem.Mol, cfg: FragmentConfig) -> Fragments | None:
    n = mol.GetNumAtoms()
    if n == 0 or n > cfg.max_heavy_atoms:
        return None
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    bonds = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].add(v)
        adj[v].add(u)
        bonds.append((min(u, v), max(u, v)))
    ring_bonds = set()
    rings = [frozenset(r) for r in mol.GetRingInfo().BondRings()]
    bond_index = {b: i for i, b in enumerate(bonds)}
    for r in rings:
        ring_bonds.update(bonds[i] for i in r)
    ring_of_bond: dict[tuple[int, int], list[frozenset[int]]] = {}
    for r in rings:
        for i in r:
            ring_of_bond.setdefault(bonds[i], []).append(r)

    atom_mass = np.array(
        [chem.element_mass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()]
    )
    whole = frozenset(range(n))
    depth_of: dict[frozenset[int], int] = {whole: 0}
    partner_of: dict[frozenset[int], frozenset[int]] = {}  # depth-1 halves of one split
    frontier = [whole]
    for d in range(1, cfg.max_depth + 1):
        new: list[frozenset[int]] = []
        for frag in frontier:
            inner = [b for b in bonds if b[0] in frag and b[1] in frag]
            acyclic = [b for b in inner if b not in ring_bonds]
            cyclic = [b for b in inner if b in ring_bonds]
            splits = []
            for b in acyclic:
                comps = _components(frag, adj, {b})
                if len(comps) == 2:
                    splits.append(comps)
                else:  # bond became a bridge only after ring opening: still a 1-bond cleavage
                    splits.append(comps if len(comps) > 1 else [])
            # ring opening: two bonds of the same ring, both still inside this fragment
            done_pairs = set()
            for b1 in cyclic:
                for ring in ring_of_bond[b1]:
                    for i2 in ring:
                        b2 = bonds[i2]
                        if b2 <= b1 or b2[0] not in frag or b2[1] not in frag:
                            continue
                        if (b1, b2) in done_pairs:
                            continue
                        done_pairs.add((b1, b2))
                        comps = _components(frag, adj, {b1, b2})
                        if len(comps) > 1:
                            splits.append(comps)
            for comps in splits:
                if d == 1 and len(comps) == 2:
                    partner_of.setdefault(comps[0], comps[1])
                    partner_of.setdefault(comps[1], comps[0])
                for c in comps:
                    if len(c) >= 1 and c not in depth_of:
                        depth_of[c] = d
                        new.append(c)
                        if len(depth_of) > cfg.max_fragments:
                            break
                if len(depth_of) > cfg.max_fragments:
                    break
            if len(depth_of) > cfg.max_fragments:
                break
        frontier = new
        if not frontier or len(depth_of) > cfg.max_fragments:
            break
    _ = bond_index
    frags = list(depth_of)
    index = {f: i for i, f in enumerate(frags)}
    masses = np.array([atom_mass[list(f)].sum() for f in frags])
    depth = np.array([depth_of[f] for f in frags], dtype=np.int64)
    partner = np.array(
        [index.get(partner_of[f], -1) if f in partner_of else -1 for f in frags], dtype=np.int64
    )
    return Fragments(masses, depth, partner, tuple(frags), n)


def select_by_weight(
    mol: Chem.Mol, fr: Fragments, bond_p: np.ndarray, max_fragments: int
) -> Fragments:
    """Keep the intact molecule and the ``max_fragments`` most probable cleavage fragments,
    weight = product of ``bond_p`` (per RDKit bond; ring bonds already sqrt) over the fragment's
    boundary bonds. Used on a larger enumeration pool so that the cap drops the least probable
    fragments instead of the last ones in enumeration (bond-index) order (user, 2026-11-21)."""
    k = len(fr.masses)
    if k - 1 <= max_fragments or mol.GetNumBonds() == 0:
        return fr
    u = np.array([b.GetBeginAtomIdx() for b in mol.GetBonds()])
    v = np.array([b.GetEndAtomIdx() for b in mol.GetBonds()])
    lp = np.log(np.clip(bond_p, 1e-4, 1 - 1e-4))
    inside = np.zeros((k, mol.GetNumAtoms()), bool)
    for i, a in enumerate(fr.atoms):
        inside[i, list(a)] = True
    logw = (inside[:, u] ^ inside[:, v]).astype(np.float64) @ lp
    cand = np.flatnonzero(fr.depth > 0)
    top = cand[np.argsort(-logw[cand], kind="stable")[:max_fragments]]
    idx = np.concatenate([np.flatnonzero(fr.depth == 0), np.sort(top)])
    remap = np.full(k, -1, np.int64)
    remap[idx] = np.arange(len(idx))
    partner = np.where(fr.partner[idx] >= 0, remap[np.maximum(fr.partner[idx], 0)], -1)
    return Fragments(
        fr.masses[idx], fr.depth[idx], partner, tuple(fr.atoms[i] for i in idx), fr.n_heavy
    )


class FragmentScorer:
    def __init__(
        self, cfg: FragmentConfig = FragmentConfig(), cache_size: int = 50_000, proton=None
    ):
        """``cache_size``: fragment tables kept per scorer (~0.2 MB each for 30 heavy atoms);
        use a small value in multi-process passes, where every worker holds its own cache.
        ``proton``: casmi.models.proton.ProtonScorer; when given, ``score`` also reports
        ``share_p`` (depth-1 explanations weighted by 2 * P(this half keeps the charge)) and
        ``charge`` (mean P over the explained depth-1 peaks); ``share_w`` stays unweighted."""
        self.cfg = cfg
        self.proton = proton
        self._frag = lru_cache(maxsize=cache_size)(self._fragments_uncached)
        self._charge = lru_cache(maxsize=cache_size)(self._charge_uncached)

    def _charge_uncached(self, smiles: str, mode: str, ce: float) -> np.ndarray | None:
        """P(fragment keeps the charge) per fragment of ``smiles``: the proton model for the two
        halves of every depth-1 split, 0.5 elsewhere (intact, depth >= 2, unknown)."""
        fr = self._frag(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if fr is None or mol is None or self.proton is None:
            return None
        p = np.full(len(fr.masses), 0.5)
        pairs, orders, idx = [], [], []
        for i in range(len(fr.masses)):
            j = int(fr.partner[i])
            if fr.depth[i] != 1 or j < 0 or j < i:
                continue
            a, b = fr.atoms[i], fr.atoms[j]
            try:
                sa = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(a), canonical=True)
                sb = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(b), canonical=True)
            except Exception:
                continue
            cut = [
                bd
                for bd in mol.GetBonds()
                if (bd.GetBeginAtomIdx() in a) != (bd.GetEndAtomIdx() in a)
            ]
            orders.append(cut[0].GetBondTypeAsDouble() if len(cut) == 1 else 1.0)
            pairs.append((sa, sb))
            idx.append((i, j))
        if pairs:
            prob = self.proton.prob(pairs, mode, orders, [ce] * len(pairs))
            for (i, j), q in zip(idx, prob, strict=True):
                p[i], p[j] = float(q), 1.0 - float(q)
        return p

    def _fragments_uncached(self, smiles: str) -> Fragments | None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return enumerate_fragments(mol, self.cfg)

    def explain(self, smiles: str, mz, precursor_mz: float, adduct: str, shallow=None):
        """Per peak: (cleavage depth, fragment index) of the simplest fragment explaining it,
        or (-1, -1). If ``shallow`` is a list, it receives per peak the set of depth <= 1
        fragment indices that explain it (for complementary-pair detection)."""
        mz = np.asarray(mz, dtype=np.float64)
        best = np.full(len(mz), -1, dtype=np.int64)
        which = np.full(len(mz), -1, dtype=np.int64)
        if shallow is not None:
            shallow.extend(set() for _ in range(len(mz)))
        fr = self._frag(smiles)
        if fr is None or len(mz) == 0:
            return best, which
        tol = np.maximum(mz * self.cfg.ppm * 1e-6, self.cfg.min_da)
        hs = np.arange(-self.cfg.h_shift, self.cfg.h_shift + 1) * M_H
        cand = (fr.masses[:, None] + hs[None, :]).ravel()  # (K*H,)
        cand_depth = np.repeat(fr.depth, len(hs))
        cand_idx = np.repeat(np.arange(len(fr.masses)), len(hs))
        order = np.argsort(cand)
        cand, cand_depth, cand_idx = cand[order], cand_depth[order], cand_idx[order]
        for shift in _ion_shifts(adduct):
            r = mz - shift  # neutral fragment mass per peak
            lo = np.searchsorted(cand, r - tol, side="left")
            hi = np.searchsorted(cand, r + tol, side="right")
            for i in np.flatnonzero(hi > lo):
                sl = slice(lo[i], hi[i])
                k = lo[i] + int(np.argmin(cand_depth[sl]))
                d = int(cand_depth[k])
                if best[i] < 0 or d < best[i]:
                    best[i], which[i] = d, int(cand_idx[k])
                if shallow is not None:
                    shallow[i].update(cand_idx[sl][cand_depth[sl] <= 1].tolist())
        return best, which

    def score_spectrum(
        self, smiles: str, mz, intensity, precursor_mz: float, adduct: str, ce: float = -1.0
    ):
        mz = np.asarray(mz, dtype=np.float64)
        it = np.asarray(intensity, dtype=np.float64)
        keep = mz < precursor_mz - self.cfg.precursor_gap
        mz, it = mz[keep], it[keep]
        nan = {k: np.nan for k in ("share", "share_w", "share_p", "n_frac", "comp", "charge")}
        if len(mz) == 0 or it.sum() <= 0:
            return nan
        shallow: list[set[int]] = []
        d, which = self.explain(smiles, mz, precursor_mz, adduct, shallow)
        ok = d >= 0
        w = np.where(ok, 1.0 / (1.0 + np.maximum(d, 0)), 0.0)
        w_p = w  # proton-weighted variant (separate feature; the plain share_w stays unmixed)
        charge = np.nan
        if self.proton is not None:
            try:
                mode = "positive" if chem.parse_adduct(adduct).charge > 0 else "negative"
            except ValueError:
                mode = "positive"
            p = self._charge(smiles, mode, float(round(ce if ce is not None else -1.0)))
            if p is not None:
                d1 = ok & (d == 1)
                pk = np.where(d1, p[np.maximum(which, 0)], 0.5)
                w_p = w * np.where(d1, 2.0 * pk, 1.0)
                if it[d1].sum() > 0:
                    charge = float((it[d1] * pk[d1]).sum() / it[d1].sum())
        # complementary pairs: two explained peaks that are the two halves of one cleavage
        comp = np.zeros(len(mz), dtype=bool)
        fr = self._frag(smiles)
        if fr is not None and ok.sum() >= 2:
            idx = np.flatnonzero(ok)
            partners = [{int(fr.partner[k]) for k in shallow[i]} - {-1} for i in idx]
            for a, i in enumerate(idx):
                if not partners[a]:
                    continue
                for b, j in enumerate(idx):
                    if a != b and partners[a] & shallow[j]:
                        comp[i] = True
                        break
        return {
            "share": float(it[ok].sum() / it.sum()),
            "share_w": float((it * w).sum() / it.sum()),
            "share_p": float((it * w_p).sum() / it.sum()) if self.proton is not None else np.nan,
            "n_frac": float(ok.mean()),
            "comp": float(it[comp].sum() / it.sum()),
            "charge": charge,
        }

    def score(self, smiles: str, spectra, precursor_mz, adducts, ces=None) -> dict[str, float]:
        """Mean over a molecule's spectra (nan if no usable peaks). ``ces``: collision energy per
        spectrum (floats; -1 unknown), used by the proton model."""
        ces = list(ces) if ces is not None else [-1.0] * len(spectra)
        vals = [
            self.score_spectrum(smiles, mz, it, p, a, ce)
            for (mz, it), p, a, ce in zip(spectra, precursor_mz, adducts, ces, strict=True)
        ]
        out = {}
        for k in ("share", "share_w", "share_p", "n_frac", "comp", "charge"):
            v = [x[k] for x in vals if not np.isnan(x[k])]
            out[k] = float(np.mean(v)) if v else np.nan
        return out

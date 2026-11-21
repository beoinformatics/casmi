"""Fragment identities and clean per-spectrum observation counts.

Idea (user, 2026-11-21): learn per piece across molecules. The bond table says how easily a bond
breaks; this records what happens to the resulting piece: is it seen as an ion, at which H shift,
with how much intensity. Counting must not credit a piece for a peak that another piece of the
same molecule explains equally well, so every peak is classified first:

  clean    exactly one identity of the molecule has an ion (any H shift) within tolerance
  shared   several identities contend; kept as records for a later split-credit pass
  isotope  a stronger peak sits one 13C spacing below: likely an isotope peak, never a positive

and every in-range identity of the molecule gets one status per spectrum:

  clean        at least one clean peak
  shared       matched, but only through shared peaks
  isotope      matched only by isotope-suspect peaks (excluded from rates downstream)
  unobserved   no peak at any of its ions (always unambiguous)

Identity = canonical SMILES of the fragment's heavy atoms with explicit H counts, so the atoms
that lost a neighbour are visible ([CH2] where the parent had CH2-R), no stereo.

A large piece is "this molecule minus something small", so its identity is unique to its parent
and never recurs (user, 2026-11-21: the long tail). Two coarser keys per piece recur instead:

  loss   canonical SMILES of everything the piece lost (the complement, '.'-joined if the second
         cut split it), no stereo; "" when it has more than LOSS_MAX heavy atoms
  site   per cut atom: the piece's atoms within SITE_RADIUS bonds of it, the cut atom marked
         with isotope 1, no stereo: where the charge / radical sits and stability is decided.
         A piece with two cut atoms contributes to two site keys.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from casmi.formula import M_H, M_PROTON
from casmi.physics import D13C, DA, KS, LOW, PPM, FragTable

SITE_RADIUS = 2
LOSS_MAX = 15  # heavy atoms: a larger complement means a small piece, whose identity recurs
CONTROL = 0.05  # Da: ions shifted by this measure the chance-match rate
MIN_REL = 0.01  # peaks below this share of the base peak are ignored


def identities(t: FragTable) -> list[str]:
    """Identity string of every fragment row of the table."""
    return [
        Chem.MolFragmentToSmiles(
            t.mol,
            atomsToUse=sorted(t.fr.atoms[k]),
            canonical=True,
            allHsExplicit=True,
            isomericSmiles=False,
        )
        for k in t.keep
    ]


def context_keys(t: FragTable) -> tuple[list[str], list[list[str]], list[int]]:
    """Per fragment row: loss string, cut-site strings (one per cut atom), loss heavy atoms."""
    m = Chem.Mol(t.mol)
    Chem.RemoveStereochemistry(m)
    n = m.GetNumAtoms()
    adj = [[nb.GetIdx() for nb in a.GetNeighbors()] for a in m.GetAtoms()]
    everything = set(range(n))
    cache: dict = {}
    loss, site, n_loss = [], [], []
    for k in t.keep:
        piece = t.fr.atoms[k]
        rest = sorted(everything - piece)
        n_loss.append(len(rest))
        loss.append(
            Chem.MolFragmentToSmiles(
                m, atomsToUse=rest, canonical=True, allHsExplicit=True, isomericSmiles=False
            )
            if 0 < len(rest) <= LOSS_MAX
            else ""
        )
        sites = []
        for c in sorted(i for i in piece if any(j not in piece for j in adj[i])):
            seen, frontier = {c}, [c]
            for _ in range(SITE_RADIUS):
                frontier = [j for i in frontier for j in adj[i] if j in piece and j not in seen]
                seen.update(frontier)
            key = (c, tuple(sorted(seen)))
            if key not in cache:
                m.GetAtomWithIdx(c).SetIsotope(1)
                cache[key] = Chem.MolFragmentToSmiles(
                    m,
                    atomsToUse=list(key[1]),
                    canonical=True,
                    allHsExplicit=True,
                    isomericSmiles=True,
                )
                m.GetAtomWithIdx(c).SetIsotope(0)
            sites.append(cache[key])
        site.append(sites)
    return loss, site, n_loss


def key_hash(pol: str, depth: int, ident: str, kind: str = "ident") -> int:
    """Stable 63-bit key of (key kind, polarity, depth, string)."""
    tag = f"{pol}|{depth}|{ident}" if kind == "ident" else f"{kind}|{pol}|{depth}|{ident}"
    h = hashlib.blake2b(tag.encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") >> 1


@dataclass
class Observation:
    ids: np.ndarray  # (n,) local identity ids present (an ion in range)
    status: np.ndarray  # (n,) 0 unobserved, 1 clean, 2 shared only, 3 isotope only
    k_clean: np.ndarray  # (n, 7) clean peaks per H shift
    k_shared: np.ndarray  # (n, 7) shared peaks per H shift (uncredited)
    int_clean: np.ndarray  # (n,) observed intensity share on clean peaks
    int_shared: np.ndarray  # (n,) intensity share of shared peaks it contends for (unsplit)
    w_share: np.ndarray  # (n,) predicted share of the in-range fragment weight
    mult: np.ndarray  # (n,) fragment rows with this identity in range
    control: np.ndarray  # (n,) bool: a shifted (control) ion matches a peak
    shared: list  # (peak m/z, intensity share, local id, k, contender weight) per contender


def _span(sorted_x: np.ndarray, p: float, tol: float) -> tuple[int, int]:
    return int(np.searchsorted(sorted_x, p - tol)), int(np.searchsorted(sorted_x, p + tol, "right"))


def observe(
    mass: np.ndarray,
    lid: np.ndarray,
    w: np.ndarray,
    mz: np.ndarray,
    inten: np.ndarray,
    sign: float,
    prec: float,
) -> Observation | None:
    """Classify one spectrum against one molecule's fragments.

    ``mass``: (K,) neutral fragment masses; ``lid``: (K,) local identity id per fragment;
    ``w``: (K,) fragment weights; ``mz`` / ``inten``: peaks with linear intensities."""
    mz, inten = np.asarray(mz, float), np.asarray(inten, float)
    if not len(mz) or inten.max() <= 0:
        return None
    ok = (mz >= LOW) & (mz < prec - 0.5) & (inten >= MIN_REL * inten.max())
    o = np.argsort(mz[ok])
    mz, inten = mz[ok][o], inten[ok][o]
    base = mass + sign * M_PROTON
    rows = np.flatnonzero((base >= LOW) & (base < prec - 0.5))
    if not len(rows) or not len(mz):
        return None
    share = inten / inten.sum()
    tol = np.maximum(mz * PPM * 1e-6, DA)
    # isotope-suspect: a stronger peak one 13C spacing below
    iso = np.zeros(len(mz), bool)
    for j, p in enumerate(mz):
        lo, hi = _span(mz, p - D13C, tol[j])
        iso[j] = hi > lo and inten[lo:hi].max() > inten[j]
    ids, inv = np.unique(lid[rows], return_inverse=True)
    n = len(ids)
    ions = (base[rows][:, None] + KS[None, :] * M_H).ravel()
    order = np.argsort(ions)
    ions_s = ions[order]
    k_clean, k_shared = np.zeros((n, 7), np.int64), np.zeros((n, 7), np.int64)
    int_clean, int_shared = np.zeros(n), np.zeros(n)
    has_iso = np.zeros(n, bool)
    wr = w[rows].astype(float)
    shared = []
    for j, p in enumerate(mz):
        lo, hi = _span(ions_s, p, tol[j])
        if hi == lo:
            continue
        hit = order[lo:hi]
        loc, k = inv[hit // 7], hit % 7
        if iso[j]:
            has_iso[loc] = True
            continue
        pairs = np.unique(np.stack([loc, k], 1), axis=0)
        if len(np.unique(loc)) == 1:
            k_clean[pairs[0, 0], pairs[0, 1]] += 1
            int_clean[pairs[0, 0]] += share[j]
            continue
        for a, b in pairs:
            k_shared[a, b] += 1
            cw = float(wr[hit // 7][(loc == a) & (k == b)].sum())
            shared.append((float(p), float(share[j]), int(ids[a]), int(KS[b]), cw))
        int_shared[np.unique(loc)] += share[j]
    seen_clean, seen_shared = k_clean.any(1), k_shared.any(1)
    status = np.where(seen_clean, 1, np.where(seen_shared, 2, np.where(has_iso, 3, 0)))
    real = mz[~iso]
    ctl = np.zeros(n, bool)
    if len(real):
        c = ions + CONTROL
        ct = np.maximum(c * PPM * 1e-6, DA)
        m = np.searchsorted(real, c - ct) < np.searchsorted(real, c + ct, side="right")
        np.logical_or.at(ctl, np.repeat(inv, 7), m)
    return Observation(
        ids=ids,
        status=status,
        k_clean=k_clean,
        k_shared=k_shared,
        int_clean=int_clean,
        int_shared=int_shared,
        w_share=np.bincount(inv, weights=wr, minlength=n) / max(wr.sum(), 1e-300),
        mult=np.bincount(inv, minlength=n),
        control=ctl,
        shared=shared,
    )

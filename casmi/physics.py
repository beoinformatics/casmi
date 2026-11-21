"""Training-free physics scorer: does a candidate's fragmentation explain a spectrum?

The "lego physics" of meta/plan_formula_density.md (milestones 1b-1d), validated on the
within-formula gate with scripts/count_model.py; this module is the pipeline version.

  1. Fragments: connected heavy-atom pieces after <= ``depth`` cleavages (casmi.fragment: one
     bridge bond, or a ring opened by two bonds of the same ring, per step); intact molecule
     dropped.
  2. Weight per fragment: product over its boundary bonds of p_b, the bond's cleavage
     probability at the spectrum's energy per vibrational mode x (casmi.bondtable: barriers
     fitted per bond key on training spectra; ring bonds sqrt so an opening weighs p_i p_j).
     Optional: x 2 P(this piece keeps the charge) for single cleavages (proton model), and
     competing-channel survival exp(-sum of internal rates at gamma x).
  3. One fragment, one unit: the weight is split over ion variants, H shifts k = -3..3 (fixed
     prior) x isotope envelope from the fragment's C/H/O/S counts; peaks of equal mass add up.
  4. Score: cosine(observed sqrt intensities, sqrt predicted counts), peaks 50 .. precursor - 0.5,
     mean over the molecule's spectra.

No learned weights except the counted bond table / fitted barriers (and the optional proton
model). Spectra: (mz, sqrt intensity, precursor m/z, +1 / -1 polarity, CE in eV or NaN).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from casmi.bondtable import BarrierTable, BondTable, bond_rates, energy_per_dof
from casmi.formula import M_H, M_PROTON
from casmi.fragment import FragmentConfig, Fragments, enumerate_fragments, select_by_weight

RDLogger.DisableLog("rdApp.*")
D13C = 1.0033548
KS = np.arange(-3, 4)
H_PRIOR = np.array([0.02, 0.08, 0.35, 0.35, 0.12, 0.06, 0.02])  # k = -1 cut piece, 0 one H gained
PPM, DA, LOW, BIN = 10.0, 0.003, 50.0, 0.005
X_DEFAULT = 12.8  # energy per mode when the CE is unknown (median of the training bins)
M_NA, M_K = 22.989218, 38.963158
M_CO, M_H2O = 27.994915, 18.010565
# rearrangement losses: (mass, carbons needed, oxygens needed)
LOSS_DEF = {
    "CO": (M_CO, 1, 1),
    "2CO": (2 * M_CO, 2, 2),
    "H2O": (M_H2O, 0, 1),
    "CO+H2O": (M_CO + M_H2O, 1, 2),
}
H_PSEUDO = 50.0  # backoff pseudo-matches towards the polarity-level H-shift distribution


@dataclass
class FragTable:
    mass: np.ndarray  # (K,) neutral fragment mass with its atoms' own H
    depth: np.ndarray
    env: np.ndarray  # (K, 3) isotope envelope M, M+1, M+2 (sums to 1)
    bound: np.ndarray  # (K, n_bonds) 1 if the bond has exactly one end in the fragment
    inner: np.ndarray  # (K, n_bonds) 1 if both ends inside
    ring: np.ndarray  # (n_bonds,) bond in a ring
    pairs: np.ndarray  # (n_pairs, 2) same-ring bond pairs
    pair_in: np.ndarray  # (K, n_pairs) both bonds of the pair inside
    mol: Chem.Mol
    fr: Fragments
    keep: np.ndarray  # indices into fr of the kept fragments (depth > 0)
    n_all: int  # all atoms incl. H (vibrational modes 3N - 6)
    nc: np.ndarray  # (K,) carbons per fragment
    no: np.ndarray  # (K,) oxygens per fragment
    hkeys: list  # (K,) "kind|element|order" of the fragment's first boundary bond ("" none)


def frag_table(
    smiles: str, depth: int = 2, max_frag: int = 6000, select=None, pool: int = 30000
) -> FragTable | None:
    """``select``: a BarrierTable; enumerate up to ``pool`` fragments and keep the ``max_frag``
    most probable at the default energy (casmi.fragment.select_by_weight). None: the first
    ``max_frag`` in enumeration order (022 / 023)."""
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumBonds() == 0:
        return None
    cap = pool if select is not None else max_frag
    fr = enumerate_fragments(m, FragmentConfig(max_depth=depth, max_fragments=cap))
    if fr is None:
        return None
    if select is not None:
        fr = select_by_weight(m, fr, select.bond_p(m, X_DEFAULT), max_frag)
    sym = np.array([a.GetSymbol() for a in m.GetAtoms()])
    nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    keep = np.flatnonzero(fr.depth > 0)
    idx = [np.fromiter(fr.atoms[k], int) for k in keep]
    inside = np.zeros((len(idx), m.GetNumAtoms()), bool)
    for r, i in enumerate(idx):
        inside[r, i] = True
    u = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()])
    v = np.array([b.GetEndAtomIdx() for b in m.GetBonds()])
    nc = np.array([(sym[i] == "C").sum() for i in idx])
    no = np.array([(sym[i] == "O").sum() for i in idx])
    ns = np.array([(sym[i] == "S").sum() for i in idx])
    nhf = np.array([nh[i].sum() for i in idx])
    r1 = 0.0107 * nc + 0.000115 * nhf + 0.00038 * no + 0.0079 * ns
    r2 = r1**2 / 2 + 0.00205 * no + 0.0442 * ns
    env = np.stack([np.ones_like(r1), r1, r2], 1)
    env /= env.sum(1, keepdims=True)
    inner = (inside[:, u] & inside[:, v]).astype(float)
    pairs = np.array(
        sorted(
            {
                (min(a, b), max(a, b))
                for r in m.GetRingInfo().BondRings()
                for i, a in enumerate(r)
                for b in r[i + 1 :]
            }
        ),
        dtype=np.int64,
    ).reshape(-1, 2)
    pair_in = (
        inner[:, pairs[:, 0]] * inner[:, pairs[:, 1]] if len(pairs) else np.zeros((len(idx), 0))
    )
    bl = list(m.GetBonds())
    bound = (inside[:, u] ^ inside[:, v]).astype(float)
    hkeys = []
    for r, bi in enumerate(np.where(bound.any(1), bound.argmax(1), -1)):
        if bi < 0:
            hkeys.append("")
            continue
        bd = bl[bi]
        a0 = bd.GetBeginAtomIdx()
        el = sym[a0] if inside[r, a0] else sym[bd.GetEndAtomIdx()]
        order = "a" if bd.GetIsAromatic() else str(int(bd.GetBondTypeAsDouble()))
        hkeys.append(f"{'ring' if bd.IsInRing() else 'bridge'}|{el}|{order}")
    return FragTable(
        mass=fr.masses[keep],
        depth=fr.depth[keep],
        env=env,
        bound=bound,
        inner=inner,
        ring=np.array([b.IsInRing() for b in m.GetBonds()]),
        pairs=pairs,
        pair_in=pair_in,
        mol=m,
        fr=fr,
        keep=keep,
        n_all=m.GetNumAtoms() + int(nh.sum()),
        nc=nc,
        no=no,
        hkeys=hkeys,
    )


def flat_mol(mol: Chem.Mol) -> Chem.Mol:
    """Stereo-free copy for piece_string (RDKit cannot canonicalise a fragment that cuts through
    a stereo double bond; the stereo-free strings are identical otherwise)."""
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return m


def piece_string(mol: Chem.Mol, atoms) -> str:
    """Identity of a fragment: canonical SMILES of its heavy atoms with their parent H counts
    (cut atoms show as under-bonded), no stereo; ``mol`` from flat_mol. Shared with
    casmi.fragtable."""
    return Chem.MolFragmentToSmiles(
        mol, atomsToUse=sorted(atoms), canonical=True, allHsExplicit=True, isomericSmiles=False
    )


def sticks(t: FragTable, sign: float, w: np.ndarray, hp: np.ndarray | None = None):
    """Ion sticks (m/z, weight): each fragment's weight split over H shifts x isotopes;
    ``hp``: (K, 7) per-fragment shift shares (default: the fixed prior for all)."""
    if hp is None:
        hp = np.broadcast_to(H_PRIOR / H_PRIOR.sum(), (len(t.mass), len(KS)))
    dm = np.array([0.0, D13C, 2 * D13C])
    mz = t.mass[:, None, None] + sign * M_PROTON + KS[None, :, None] * M_H + dm[None, None, :]
    wt = w[:, None, None] * hp[:, :, None] * t.env[:, None, :]
    ok = wt > 0
    return mz[ok], wt[ok]


def cosine(mz, it, smz, swt, prec: float) -> float:
    """cosine(observed sqrt intensities, sqrt predicted counts) on LOW .. prec - 0.5."""
    keep = (smz >= LOW) & (smz < prec - 0.5)
    smz, swt = smz[keep], swt[keep]
    ok = (mz >= LOW) & (mz < prec - 0.5)
    mz, it = mz[ok], it[ok]
    if not len(smz) or not len(mz) or it.sum() <= 0:
        return 0.0
    o = np.argsort(smz)
    smz, cw = smz[o], np.concatenate([[0.0], np.cumsum(swt[o])])
    tol = np.maximum(mz * PPM * 1e-6, DA)
    lo, hi = np.searchsorted(smz, mz - tol), np.searchsorted(smz, mz + tol, side="right")
    at = np.sqrt(np.maximum(cw[hi] - cw[lo], 0))
    b = np.bincount(np.floor((smz - LOW) / BIN).astype(np.int64), weights=swt[o])
    return float((it * at).sum() / (np.linalg.norm(it) * np.sqrt(b.sum()) + 1e-12))


class Variants:
    """Counted ion-variant table (scripts/build_variant_table.py): H-shift prior per cut key,
    Na+/K+ cation share, rearrangement-loss rates. One fragment, one unit split over variants."""

    def __init__(self, path: str):
        import json

        with open(path) as f:
            self.v = json.load(f)
        self.cation_share = {}
        for a, c in self.v["cation"].items():
            cm = M_NA if a == "[M+Na]+" else M_K
            self.cation_share[cm] = c["p_cation"] / max(c["p_cation"] + c["p_h"], 1e-9)
        self._hp: dict = {}

    def h_prior(self, key: str, pos: bool) -> np.ndarray:
        pol = "+" if pos else "-"
        full = f"{pol}|{key}"
        if full not in self._hp:
            base = np.array(self.v["hshift"].get(pol, H_PRIOR), float)
            base = base / base.sum()
            c = np.array(self.v["hshift"].get(full, [0] * 7), float) if key else np.zeros(7)
            self._hp[full] = (c + H_PSEUDO * base) / (c.sum() + H_PSEUDO)
        return self._hp[full]

    def counted_hp(self, t: FragTable, pos: bool) -> np.ndarray:
        """(K, 7) counted H-shift shares per fragment (by its first cut key)."""
        return np.stack([self.h_prior(k, pos) for k in t.hkeys])

    def sticks(
        self, t: FragTable, sign: float, w: np.ndarray, prec: float, hp: np.ndarray | None = None
    ):
        """Ion sticks with counted H shifts (or ``hp``, (K, 7) per-fragment shares),
        cation-retaining ions ([M+Na]+ / [M+K]+ spectra) and rearrangement losses of every ion
        and of the precursor."""
        from rdkit.Chem import Descriptors

        pos = sign > 0
        if hp is None:
            hp = self.counted_hp(t, pos)
        dm = np.array([0.0, D13C, 2 * D13C])
        main = w.astype(float).copy()
        out_mz, out_w = [], []
        cat = None
        if pos:
            mw = Descriptors.ExactMolWt(t.mol)
            cat = next((c for c in (M_NA, M_K) if abs(prec - mw - c) < 0.01), None)
        if cat is not None:
            share = self.cation_share.get(cat, 0.0)
            out_mz.append((t.mass[:, None] + cat + dm[None, :]).ravel())
            out_w.append((w[:, None] * share * t.env).ravel())
            main = main * (1 - share)
        losses = []
        for name, (lm, c, o) in LOSS_DEF.items():
            rate = self.v["loss"].get(name, {}).get("rate", 0.0)
            ok = (t.nc >= c) & (t.no >= o)
            if rate > 0 and ok.any():
                losses.append((lm, rate * ok))
        main = main * (1 - (sum(r for _, r in losses) if losses else 0.0))
        base_mz = t.mass[:, None, None] + sign * M_PROTON + KS[None, :, None] * M_H
        base_mz = base_mz + dm[None, None, :]
        base_w = hp[:, :, None] * t.env[:, None, :]
        out_mz.append(base_mz.ravel())
        out_w.append((main[:, None, None] * base_w).ravel())
        for lm, r in losses:
            out_mz.append((base_mz - lm).ravel())
            out_w.append(((w * r)[:, None, None] * base_w).ravel())
        syms = [a.GetSymbol() for a in t.mol.GetAtoms()]
        mc, mo = syms.count("C"), syms.count("O")
        for name, (lm, c, o) in LOSS_DEF.items():
            pr = self.v["precursor_loss"].get(name, {}).get("rate", 0.0)
            if pr > 0 and mc >= c and mo >= o:
                out_mz.append(np.array([prec - lm]))
                out_w.append(np.array([pr]))
        mz, wt = np.concatenate(out_mz), np.concatenate(out_w)
        ok = wt > 0
        return mz[ok], wt[ok]


class PhysicsScorer:
    """``barriers``: casmi.bondtable.BarrierTable path prefix (energy-resolved p_b); ``bond_table``:
    pooled BondTable, used when a spectrum's CE is unknown and ``infer_ce`` is off; ``proton``:
    casmi.models.proton model dir (charge retention); ``gamma``: competing-channel survival at
    x_f = gamma x (None = off)."""

    def __init__(
        self,
        barriers: str,
        bond_table: str = "",
        proton: str = "",
        depth: int = 2,
        max_frag: int = 6000,
        gamma: float | None = None,
        variants: str = "",
        cache_size: int = 48,  # fragment tables are several MB each (K x n_bonds matrices)
        frag_select: bool = False,  # cap by physics weight, not enumeration order (frag_table)
        profile: str = "",  # casmi.models.peakprofile checkpoint: learned H-shift shares
        profile_mix: float = 1.0,  # share of the learned profile vs the counted / fixed one
        profile_all: bool = False,  # learned shares for every fragment, not only near peaks
        fragcorr: str = "",  # casmi.fragcorr table: per-fragment correction of the bond weights
        fragcorr_variant: str = "any",
        fragcorr_beta: float = 1.0,  # weight x correction^beta (0 = today's scorer)
    ):
        self.bar = BarrierTable(barriers)
        self.bt = BondTable(bond_table) if bond_table else None
        self.proton = None
        if proton:
            from casmi.models.proton import ProtonScorer

            self.proton = ProtonScorer(proton, fp_cache=5000)
        self.depth, self.max_frag, self.gamma = depth, max_frag, gamma
        self.frag_select = frag_select
        self.variants = Variants(variants) if variants else None
        self._tabs: OrderedDict = OrderedDict()
        self._charge: OrderedDict = OrderedDict()
        self.cache_size = cache_size
        self.profile = None
        self.profile_mix = profile_mix
        self.profile_all = profile_all
        self.fragcorr = None
        self.fragcorr_beta = fragcorr_beta
        if fragcorr:
            from casmi.fragcorr import FragmentCorrection

            self.fragcorr = FragmentCorrection(fragcorr, fragcorr_variant)
        if profile:
            from casmi.models.peakprofile import ProfileModel

            self.profile = ProfileModel(profile)
        self._ident: OrderedDict = OrderedDict()  # (smiles, depth) -> (flat mol, {row: string})

    def table(self, smiles: str, depth: int | None = None) -> FragTable | None:
        key = (smiles, depth or self.depth)
        if key in self._tabs:
            self._tabs.move_to_end(key)
            return self._tabs[key]
        t = frag_table(smiles, key[1], self.max_frag, self.bar if self.frag_select else None)
        self._tabs[key] = t
        if len(self._tabs) > self.cache_size:
            self._tabs.popitem(last=False)
        return t

    def charge(self, t: FragTable, smiles: str, mode: str, ce: float) -> np.ndarray:
        """2 P(piece keeps the charge) for both halves of each single cleavage, 1 deeper."""
        ce10 = 40.0 if not np.isfinite(ce) or ce <= 0 else float(round(ce, -1))
        key = (smiles, len(t.mass), mode, ce10)
        if key in self._charge:
            return self._charge[key]
        fr, mol = t.fr, t.mol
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
            prob = self.proton.prob(pairs, mode, orders, [ce10] * len(pairs))
            for (i, j), q in zip(idx, prob, strict=True):
                p[i], p[j] = float(q), 1.0 - float(q)
        out = 2.0 * p[t.keep]
        self._charge[key] = out
        if len(self._charge) > 4 * self.cache_size:
            self._charge.popitem(last=False)
        return out

    def weights(self, t: FragTable, smiles: str, x: float, sign: float, ce: float) -> np.ndarray:
        if np.isfinite(x):
            p = np.clip(self.bar.bond_p(t.mol, x), 1e-4, 1 - 1e-4)
        elif self.bt is not None:
            p = np.clip(self.bt.bond_p(t.mol), 1e-4, 1 - 1e-4)
        else:
            x = X_DEFAULT
            p = np.clip(self.bar.bond_p(t.mol, x), 1e-4, 1 - 1e-4)
        w = np.exp(t.bound @ np.log(p))
        if self.gamma is not None:
            k = bond_rates(self.bar, t.mol, self.gamma * (x if np.isfinite(x) else X_DEFAULT))
            tot = t.inner @ np.where(t.ring, 0.0, k)
            if len(t.pairs):
                tot = tot + t.pair_in @ np.sqrt(k[t.pairs[:, 0]] * k[t.pairs[:, 1]])
            w = w * np.exp(-tot)
        if self.proton is not None:
            w = w * self.charge(t, smiles, "positive" if sign > 0 else "negative", ce)
        if self.fragcorr is not None and self.fragcorr_beta != 0:
            w = w * self.fragcorr.factors(t, smiles, sign > 0) ** self.fragcorr_beta
        return w

    def shift_shares(self, t: FragTable, smiles: str, depth, sign, prec, mz, x) -> np.ndarray:
        """(K, 7) H-shift shares per fragment. Without a profile model: the counted table (or the
        fixed prior). With one: the learned profile for fragments that have an ion within
        tolerance of an observed peak, mixed with the default by ``profile_mix``; the others keep
        the default (their ions are not observed, so their split moves no matched intensity)."""
        pos = sign > 0
        if self.variants is not None:
            hp = self.variants.counted_hp(t, pos)
        else:
            hp = np.broadcast_to(H_PRIOR / H_PRIOR.sum(), (len(t.mass), len(KS))).copy()
        if self.profile is None or not len(t.mass):
            return hp
        from casmi.models.peakprofile import energy_group

        if self.profile_all:
            rows = np.arange(len(t.mass))
        else:
            obs = np.sort(mz[(mz >= LOW) & (mz < prec - 0.5)])
            if not len(obs):
                return hp
            ions = (t.mass + sign * M_PROTON)[:, None] + KS[None, :] * M_H
            tol = np.maximum(ions * PPM * 1e-6, DA)
            near = (
                np.searchsorted(obs, ions - tol) < np.searchsorted(obs, ions + tol, side="right")
            ).any(1)
            rows = np.flatnonzero(near)
        if not len(rows):
            return hp
        key = (smiles, depth or self.depth)
        if key not in self._ident:
            self._ident[key] = (flat_mol(t.mol), {})
        self._ident.move_to_end(key)
        while len(self._ident) > 4 * self.cache_size:
            self._ident.popitem(last=False)
        flat, names = self._ident[key]
        for r in rows:
            if r not in names:
                names[r] = piece_string(flat, t.fr.atoms[t.keep[r]])
        heavy = [len(t.fr.atoms[t.keep[r]]) for r in rows]
        learned = self.profile.profiles(
            [names[r] for r in rows], t.depth[rows], heavy, pos, energy_group(x)
        )
        a = self.profile_mix
        hp[rows] = (1 - a) * hp[rows] + a * learned
        return hp

    def score(self, smiles: str, spectra, depth: int | None = None) -> float:
        """Mean cosine over the spectra; NaN if the molecule cannot be fragmented."""
        t = self.table(smiles, depth)
        if t is None:
            return np.nan
        out = []
        for mz, it, prec, sign, ce in spectra:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            if not len(mz):
                continue
            x = energy_per_dof(ce, prec, t.n_all)
            w = self.weights(t, smiles, x, sign, ce)
            hp = (
                self.shift_shares(t, smiles, depth, sign, prec, mz, x)
                if self.profile is not None
                else None
            )
            if self.variants is not None:
                smz, swt = self.variants.sticks(t, sign, w, prec, hp)
            else:
                smz, swt = sticks(t, sign, w, hp)
            out.append(cosine(mz, it, smz, swt, prec))
        return float(np.mean(out)) if out else np.nan

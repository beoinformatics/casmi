"""Bond-cleavage GNN: a forward model of single-step fragmentation.

Design (user, 2026-11-15): conventional code derives, for each spectrum, the fragmentation events
that explain it with probabilities proportional to intensity (casmi.fragment assignments,
depth <= 1); a GNN then predicts, per event, the probability that it happens, plus which side
keeps the charge. Softmax over all events is a predicted spectrum, trained with cross-entropy
against the observed intensity distribution and judged by cosine against the observed spectrum.

Events of a molecule with bridge/ring bonds b_0..b_{M-1} and same-ring bond pairs q_0..q_{P-1}:
  0                       intact ion (no cleavage)
  1 + 2k + side           bridge bond k broken, ``side`` 0/1 = which half keeps the charge
                          (ring bonds have these slots too but no fragment: masked out)
  1 + 2M + 2q + side      ring opening: both bonds of pair q broken, the ring splits in two
A single ring-bond cut leaves the molecule in one piece and produces no peak, so it is not an
event here; it becomes a silent intermediate step in the sequential (depth-2) model.

Dense adjacency (molecules are <= 80 heavy atoms), no torch_geometric dependency.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch import nn

from casmi import chem
from casmi.formula import M_H, M_PROTON
from casmi.models.propensity import N_ATOM_FEAT, N_BOND_TYPES, GINLayer, mol_graph

N_BOND_FEAT = N_BOND_TYPES + 3  # type one-hot, in ring, conjugated, is bridge
N_COND = 3  # positive mode, collision energy / 100 (-1 unknown), log precursor mass
MAX_PAIRS = 400


@dataclass(frozen=True)
class CleavageConfig:
    hidden: int = 128
    layers: int = 4
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BondTable:
    bonds: np.ndarray  # (M, 2) atom indices
    feats: np.ndarray  # (M, N_BOND_FEAT)
    sides: list  # per bond: atoms on the u side after the cut (None for ring bonds)
    pairs: np.ndarray  # (P, 2) bond indices of same-ring pairs whose joint cut splits the ring
    pair_sides: list  # per pair: atoms on the side containing bonds[i][0]
    n_atoms: int


def _component(start: int, adj: dict[int, set[int]], removed: set[tuple[int, int]]) -> set[int]:
    seen, stack = {start}, [start]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if (min(x, y), max(x, y)) in removed or y in seen:
                continue
            seen.add(y)
            stack.append(y)
    return seen


def bond_table(smiles: str) -> BondTable | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for b in mol.GetBonds():
        adj[b.GetBeginAtomIdx()].add(b.GetEndAtomIdx())
        adj[b.GetEndAtomIdx()].add(b.GetBeginAtomIdx())
    types = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    bonds, feats, sides = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = np.zeros(N_BOND_FEAT, np.float32)
        f[types.get(b.GetBondType(), 0)] = 1
        f[N_BOND_TYPES] = float(b.IsInRing())
        f[N_BOND_TYPES + 1] = float(b.GetIsConjugated())
        side = None
        if not b.IsInRing():
            side = np.array(sorted(_component(u, adj, {(min(u, v), max(u, v))})), dtype=np.int64)
            f[N_BOND_TYPES + 2] = 1.0
        bonds.append((min(u, v), max(u, v)))
        feats.append(f)
        sides.append(side)
    pairs, pair_sides, seen_pairs = [], [], set()
    for ring in mol.GetRingInfo().BondRings():
        ring = sorted(ring)
        for a in range(len(ring)):
            for c in range(a + 1, len(ring)):
                i, j = ring[a], ring[c]
                if (i, j) in seen_pairs:
                    continue
                seen_pairs.add((i, j))
                removed = {bonds[i], bonds[j]}
                comp = _component(bonds[i][0], adj, removed)
                if len(comp) < n:  # the two cuts split the molecule
                    pairs.append((i, j))
                    pair_sides.append(np.array(sorted(comp), dtype=np.int64))
                if len(pairs) >= MAX_PAIRS:
                    break
    return BondTable(
        np.array(bonds, dtype=np.int64).reshape(-1, 2),
        np.stack(feats) if feats else np.zeros((0, N_BOND_FEAT), np.float32),
        sides,
        np.array(pairs, dtype=np.int64).reshape(-1, 2),
        pair_sides,
        n,
    )


def event_index(bt: BondTable) -> dict[frozenset[int], int]:
    """Charged-fragment atom set -> event index (both sides of every bridge cut and ring pair)."""
    n, m = bt.n_atoms, len(bt.bonds)
    full = set(range(n))
    out: dict[frozenset[int], int] = {}
    for k, s in enumerate(bt.sides):
        if s is None:
            continue
        a = set(s.tolist())
        out.setdefault(frozenset(a), 1 + 2 * k)
        out.setdefault(frozenset(full - a), 2 + 2 * k)
    for q, s in enumerate(bt.pair_sides):
        a = set(s.tolist())
        out.setdefault(frozenset(a), 1 + 2 * m + 2 * q)
        out.setdefault(frozenset(full - a), 2 + 2 * m + 2 * q)
    return out


def event_masses(smiles: str) -> np.ndarray | None:
    """Neutral monoisotopic mass of every event's charged fragment, aligned with the model's
    event vector [intact, bond events (2M), pair events (2P)]; ring-bond slots are nan."""
    mol = Chem.MolFromSmiles(smiles)
    bt = bond_table(smiles)
    if mol is None or bt is None:
        return None
    atom_mass = np.array(
        [chem.element_mass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()]
    )
    m, p = len(bt.bonds), len(bt.pairs)
    out = np.full(1 + 2 * m + 2 * p, np.nan)
    out[0] = atom_mass.sum()
    for k, s in enumerate(bt.sides):
        if s is None:
            continue
        mu = atom_mass[s].sum()
        out[1 + 2 * k], out[2 + 2 * k] = mu, out[0] - mu
    for q, s in enumerate(bt.pair_sides):
        mu = atom_mass[s].sum()
        out[1 + 2 * m + 2 * q], out[2 + 2 * m + 2 * q] = mu, out[0] - mu
    return out


class CleavageModel(nn.Module):
    def __init__(self, cfg: CleavageConfig = CleavageConfig()):
        super().__init__()
        self.cfg = cfg
        hd = cfg.hidden
        self.embed = nn.Linear(N_ATOM_FEAT, hd)
        self.layers = nn.ModuleList([GINLayer(hd, cfg.dropout) for _ in range(cfg.layers)])
        self.cond = nn.Linear(N_COND, hd)
        # bridge-bond breakage logit from the two endpoints (symmetric) + bond feats + conditions
        self.bond_head = nn.Sequential(
            nn.Linear(3 * hd + N_BOND_FEAT, hd),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hd, 1),
        )
        # charge side of a bridge cut: which endpoint's half keeps the charge (antisymmetric)
        self.side_head = nn.Sequential(
            nn.Linear(2 * hd + N_BOND_FEAT, hd), nn.GELU(), nn.Linear(hd, 1)
        )
        # ring opening: pair of bond embeddings (symmetric) + conditions
        self.pair_head = nn.Sequential(
            nn.Linear(3 * hd, hd), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(hd, 1)
        )
        # charge side of a ring opening from the two pooled halves (antisymmetric)
        self.pair_side_head = nn.Sequential(nn.Linear(2 * hd, hd), nn.GELU(), nn.Linear(hd, 1))
        self.intact_head = nn.Sequential(nn.Linear(2 * hd, hd), nn.GELU(), nn.Linear(hd, 1))

    @staticmethod
    def _log_side(logit_a: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [torch.nn.functional.logsigmoid(logit_a), torch.nn.functional.logsigmoid(-logit_a)],
            -1,
        )

    def forward(
        self, x, adj, node_mask, bonds, bond_mask, bond_feat, cond, pairs, pair_mask, pair_side
    ):
        """x (B,N,F), adj (B,T,N,N), node_mask (B,N), bonds (B,M,2) long, bond_mask (B,M),
        bond_feat (B,M,Fb), cond (B,N_COND), pairs (B,P,2) long bond indices, pair_mask (B,P),
        pair_side (B,P,N) atoms of the side containing bonds[pair[0]][0]
        -> event log-probabilities (B, 1 + 2M + 2P). Padded / ring-bond slots get -inf."""
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, adj)
        h = h * node_mask.unsqueeze(-1)
        c = self.cond(cond)  # (B, H)
        B, M, _ = bonds.shape
        H = h.shape[-1]
        hu = torch.gather(h, 1, bonds[..., 0].unsqueeze(-1).expand(-1, -1, H))
        hv = torch.gather(h, 1, bonds[..., 1].unsqueeze(-1).expand(-1, -1, H))
        e = hu + hv  # (B, M, H) symmetric bond embedding
        cb = c.unsqueeze(1).expand(-1, M, -1)
        brk = self.bond_head(torch.cat([e, (hu - hv).abs(), cb, bond_feat], -1)).squeeze(-1)
        s_uv = self.side_head(torch.cat([hu, hv, bond_feat], -1)).squeeze(-1)
        s_vu = self.side_head(torch.cat([hv, hu, bond_feat], -1)).squeeze(-1)
        ev_b = (brk.unsqueeze(-1) + self._log_side(0.5 * (s_uv - s_vu))).reshape(B, 2 * M)
        # bridge bonds only: ring bonds (is_bridge feature 0) produce no fragment on their own
        valid_b = (bond_mask > 0) & (bond_feat[..., N_BOND_TYPES + 2] > 0)
        ev_b = ev_b.masked_fill(valid_b.repeat_interleave(2, dim=1).logical_not(), float("-inf"))

        P = pairs.shape[1]
        if P:
            ei = torch.gather(e, 1, pairs[..., 0].unsqueeze(-1).expand(-1, -1, H))
            ej = torch.gather(e, 1, pairs[..., 1].unsqueeze(-1).expand(-1, -1, H))
            cp = c.unsqueeze(1).expand(-1, P, -1)
            opn = self.pair_head(torch.cat([ei + ej, (ei - ej).abs(), cp], -1)).squeeze(-1)
            other = node_mask.unsqueeze(1) * (1.0 - pair_side)
            pa = torch.einsum("bpn,bnh->bph", pair_side, h) / pair_side.sum(-1, keepdim=True).clamp(
                min=1.0
            )
            pb = torch.einsum("bpn,bnh->bph", other, h) / other.sum(-1, keepdim=True).clamp(min=1.0)
            s_ab = self.pair_side_head(torch.cat([pa, pb], -1)).squeeze(-1)
            s_ba = self.pair_side_head(torch.cat([pb, pa], -1)).squeeze(-1)
            ev_p = (opn.unsqueeze(-1) + self._log_side(0.5 * (s_ab - s_ba))).reshape(B, 2 * P)
            ev_p = ev_p.masked_fill(
                (pair_mask > 0).repeat_interleave(2, dim=1).logical_not(), float("-inf")
            )
        else:
            ev_p = torch.zeros(B, 0, device=h.device)
        pooled = h.sum(1) / node_mask.sum(1, keepdim=True).clamp(min=1.0)
        intact = self.intact_head(torch.cat([pooled, c], -1))  # (B, 1)
        logits = torch.cat([intact, ev_b, ev_p], 1)
        return torch.log_softmax(logits, dim=1)


def molecule_tensors(smiles: str, cond: np.ndarray):
    """Unbatched tensors for one molecule (batch of 1), or None."""
    g, bt = mol_graph(smiles), bond_table(smiles)
    if g is None or bt is None:
        return None
    x, adj = g
    n, p = x.shape[0], len(bt.pairs)
    ps = np.zeros((1, p, n), np.float32)
    for q, s in enumerate(bt.pair_sides):
        ps[0, q, s] = 1
    t = torch.from_numpy
    return (
        t(x)[None],
        t(adj)[None],
        torch.ones(1, n),
        t(bt.bonds)[None],
        torch.ones(1, len(bt.bonds)),
        t(bt.feats)[None],
        t(np.asarray(cond, np.float32))[None],
        t(bt.pairs)[None],
        torch.ones(1, p),
        t(ps),
    )


class ForwardScorer:
    MAX_CACHE = 20_000

    def __init__(self, path: str, ppm: float = 15.0, min_da: float = 0.003):
        cfg = json.loads((Path(path) / "config.json").read_text())["model"]
        self.model = CleavageModel(CleavageConfig(**cfg))
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location="cpu"))
        self.model.eval()
        self.ppm, self.min_da = ppm, min_da
        self._cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray] | None] = {}

    @torch.no_grad()
    def predict(self, smiles: str, positive: bool, precursor_mz: float, ce: float = -1.0):
        key = (smiles, int(positive), round(float(ce), 1))
        if key not in self._cache:
            if len(self._cache) >= self.MAX_CACHE:  # bounded: inference runs ~400 molecules
                self._cache.clear()
            em = event_masses(smiles)
            cond = np.array(
                [float(positive), ce / 100.0 if ce >= 0 else -1.0, float(np.log(precursor_mz))],
                np.float32,
            )
            tens = molecule_tensors(smiles, cond)
            if em is None or tens is None:
                self._cache[key] = None
            else:
                p = self.model(*tens).exp()[0].numpy()
                p = np.where(np.isnan(em), 0.0, p)
                self._cache[key] = (p, em)
        return self._cache[key]

    def score(self, smiles: str, spectra, precursor_mz, adducts, ces=None) -> float:
        """Mean over spectra of cos(sqrt predicted, sqrt observed) over *distinct* fragment
        masses: event probabilities are summed per mass (10 mDa bins) first, so identical
        fragments reached by different events count once, then each mass is matched to the best
        observed peak within tolerance over H shifts -2..+2."""
        vals = []
        ces = ces if ces is not None else [-1.0] * len(spectra)
        for (mz, it), pmz, add, ce in zip(spectra, precursor_mz, adducts, ces, strict=True):
            pos = chem.parse_adduct(add).charge > 0
            pred = self.predict(smiles, pos, float(pmz), float(ce))
            if pred is None:
                continue
            p, em = pred
            sign = 1.0 if pos else -1.0
            hist: dict[int, float] = {}
            for e in np.flatnonzero(p > 1e-4):
                key = int(round(em[e] * 100))
                hist[key] = hist.get(key, 0.0) + float(p[e])
            if not hist:
                vals.append(0.0)
                continue
            masses = np.array(list(hist), float) / 100.0
            probs = np.array(list(hist.values()), float)
            obs = np.zeros(len(masses))
            mz = np.asarray(mz)
            it = np.asarray(it)
            for i, m0 in enumerate(masses):
                best = 0.0
                for h in range(-2, 3):
                    target = m0 + sign * M_PROTON + h * M_H
                    tol = max(target * self.ppm * 1e-6, self.min_da)
                    j = np.searchsorted(mz, target - tol)
                    k = np.searchsorted(mz, target + tol, side="right")
                    if k > j:
                        best = max(best, float(it[j:k].max()))
                obs[i] = best
            if obs.sum() <= 0:
                vals.append(0.0)
                continue
            a, b = np.sqrt(probs), np.sqrt(obs / obs.sum())
            vals.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
        return float(np.mean(vals)) if vals else np.nan


__all__ = [
    "BondTable",
    "ForwardScorer",
    "CleavageConfig",
    "CleavageModel",
    "MAX_PAIRS",
    "N_BOND_FEAT",
    "N_COND",
    "bond_table",
    "event_index",
    "event_masses",
    "mol_graph",
    "molecule_tensors",
]

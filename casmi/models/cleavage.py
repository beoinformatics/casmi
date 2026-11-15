"""Bond-cleavage GNN: a forward model of single-cleavage fragmentation.

Design (user, 2026-11-15): conventional code derives, for each spectrum, the fragmentation events
that explain it with probabilities proportional to intensity (casmi.fragment assignments,
depth <= 1: one cut bond, or two bonds of one ring); a GNN then predicts, per bond, the probability
that it breaks, plus which side keeps the charge. Softmax over all events (every bond x two sides,
plus the intact ion) is a predicted spectrum, trained with cross-entropy against the observed
intensity distribution and judged by cosine against the observed spectrum.

Events of a molecule with bonds b_1..b_m:
  0                 intact ion (no cleavage)
  1 + 2*k + side    bond k broken, ``side`` 0/1 = which half carries the charge
Ring-opening events (two bonds of one ring) are not modelled yet; their intensity is left out
of the target (renormalised), so the easy regime is bridge cleavages + intact ion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from rdkit import Chem
from torch import nn

from casmi.models.propensity import N_ATOM_FEAT, N_BOND_TYPES, GINLayer, mol_graph

N_BOND_FEAT = N_BOND_TYPES + 3  # type one-hot, in ring, conjugated, is bridge
N_COND = 3  # positive mode, collision energy / 100 (-1 unknown), log precursor mass


@dataclass(frozen=True)
class CleavageConfig:
    hidden: int = 128
    layers: int = 4
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def bond_table(smiles: str):
    """Per bond: (u, v), features, and the atom set on the u side after cutting (None for ring
    bonds). Returns (bonds (m,2), feats (m, N_BOND_FEAT), sides: list of arrays or None)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    adj = {i: set() for i in range(n)}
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
            # atoms reachable from u without crossing (u, v)
            seen, stack = {u}, [u]
            while stack:
                x = stack.pop()
                for y in adj[x]:
                    if (x, y) in ((u, v), (v, u)) or y in seen:
                        continue
                    seen.add(y)
                    stack.append(y)
            side = np.array(sorted(seen), dtype=np.int64)
            f[N_BOND_TYPES + 2] = 1.0
        bonds.append((u, v))
        feats.append(f)
        sides.append(side)
    return np.array(bonds, dtype=np.int64).reshape(-1, 2), np.stack(feats), sides


class CleavageModel(nn.Module):
    def __init__(self, cfg: CleavageConfig = CleavageConfig()):
        super().__init__()
        self.cfg = cfg
        hd = cfg.hidden
        self.embed = nn.Linear(N_ATOM_FEAT, hd)
        self.layers = nn.ModuleList([GINLayer(hd, cfg.dropout) for _ in range(cfg.layers)])
        self.cond = nn.Linear(N_COND, hd)
        # bond breakage logit from the two endpoints (symmetric) + bond features + conditions
        self.bond_head = nn.Sequential(
            nn.Linear(3 * hd + N_BOND_FEAT, hd),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hd, 1),
        )
        # charge side: which endpoint's half keeps the charge (antisymmetric by construction)
        self.side_head = nn.Sequential(
            nn.Linear(2 * hd + N_BOND_FEAT, hd), nn.GELU(), nn.Linear(hd, 1)
        )
        self.intact_head = nn.Sequential(nn.Linear(2 * hd, hd), nn.GELU(), nn.Linear(hd, 1))

    def forward(self, x, adj, node_mask, bonds, bond_mask, bond_feat, cond):
        """x (B,N,F), adj (B,T,N,N), node_mask (B,N), bonds (B,M,2) long, bond_mask (B,M),
        bond_feat (B,M,Fb), cond (B,N_COND) -> event log-probabilities (B, 1 + 2M):
        [intact, bond_0 side_u, bond_0 side_v, bond_1 side_u, ...]. Padded bonds get -inf."""
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, adj)
        h = h * node_mask.unsqueeze(-1)
        c = self.cond(cond)  # (B, H)
        B, M, _ = bonds.shape
        hu = torch.gather(h, 1, bonds[..., 0].unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        hv = torch.gather(h, 1, bonds[..., 1].unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        cb = c.unsqueeze(1).expand(-1, M, -1)
        z = torch.cat([hu + hv, (hu - hv).abs(), cb, bond_feat], -1)
        brk = self.bond_head(z).squeeze(-1)  # (B, M)
        s_uv = self.side_head(torch.cat([hu, hv, bond_feat], -1)).squeeze(-1)
        s_vu = self.side_head(torch.cat([hv, hu, bond_feat], -1)).squeeze(-1)
        side_u = 0.5 * (s_uv - s_vu)  # log-odds that the u side keeps the charge
        log_side = torch.stack(
            [torch.nn.functional.logsigmoid(side_u), torch.nn.functional.logsigmoid(-side_u)], -1
        )  # (B, M, 2)
        ev = (brk.unsqueeze(-1) + log_side).reshape(B, 2 * M)
        ev = ev.masked_fill(bond_mask.repeat_interleave(2, dim=1) <= 0, float("-inf"))
        pooled = h.sum(1) / node_mask.sum(1, keepdim=True).clamp(min=1.0)
        intact = self.intact_head(torch.cat([pooled, c], -1))  # (B, 1)
        logits = torch.cat([intact, ev], 1)
        return torch.log_softmax(logits, dim=1)


__all__ = [
    "CleavageConfig",
    "CleavageModel",
    "N_BOND_FEAT",
    "N_COND",
    "bond_table",
    "event_masses",
    "mol_graph",
]


def event_masses(smiles: str) -> np.ndarray | None:
    """Neutral monoisotopic mass of every event's charged fragment, aligned with the model's
    event vector: [intact, bond_0 side_u, bond_0 side_v, ...]. Ring bonds get nan (no event)."""
    from casmi import chem
    from casmi.formula import M_H

    mol = Chem.MolFromSmiles(smiles)
    bt = bond_table(smiles)
    if mol is None or bt is None:
        return None
    atom_mass = np.array(
        [chem.element_mass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()]
    )
    bonds, _, sides = bt
    out = np.full(1 + 2 * len(bonds), np.nan)
    out[0] = atom_mass.sum()
    for k, s in enumerate(sides):
        if s is None:
            continue
        mu = atom_mass[s].sum()
        out[1 + 2 * k], out[2 + 2 * k] = mu, out[0] - mu
    return out

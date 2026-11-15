"""Fragment-propensity GNN: which of two assigned peaks is larger, and by how much.

Design (user, 2026-11-15): the whole candidate molecule is the graph; a peak pair (A, B) is
indicated by two binary node slots (atom in fragment A / in fragment B); the readout predicts
log(area_A / area_B). Message passing runs once per molecule *without* the slots, so one GNN pass
serves every pair of that molecule; the slots enter at the readout, which pools node embeddings
over A, B, A∩B and the whole molecule, concatenates pair features (H shifts, depths, log masses,
cut-bond counts) and conditions (adduct family, collision energy), and is antisymmetrised:

    f(A, B) = (g(A, B) - g(B, A)) / 2

so swapping A and B flips the sign by construction. Loss: Huber on the log ratio. Metric: pairwise
ordering accuracy.

Dense adjacency (molecules are <= 80 heavy atoms), no torch_geometric dependency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from rdkit import Chem
from torch import nn

ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]  # + other
N_ATOM_FEAT = len(ELEMENTS) + 1 + 6 + 5 + 3  # element, degree(0-5), numH(0-4), aromatic/ring/charge
N_BOND_TYPES = 4  # single, double, triple, aromatic
N_PAIR_FEAT = 12
MAX_ATOMS = 80


@dataclass(frozen=True)
class PropensityConfig:
    hidden: int = 128
    layers: int = 4
    dropout: float = 0.1
    n_adducts: int = 16

    def to_dict(self) -> dict:
        return asdict(self)


def mol_graph(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(atom features (N, F) float32, adjacency (T, N, N) float32 per bond type) or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > MAX_ATOMS:
        return None
    n = mol.GetNumAtoms()
    x = np.zeros((n, N_ATOM_FEAT), dtype=np.float32)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        sym = a.GetSymbol()
        x[i, ELEMENTS.index(sym) if sym in ELEMENTS else len(ELEMENTS)] = 1
        off = len(ELEMENTS) + 1
        x[i, off + min(a.GetDegree(), 5)] = 1
        off += 6
        x[i, off + min(a.GetTotalNumHs(), 4)] = 1
        off += 5
        x[i, off] = float(a.GetIsAromatic())
        x[i, off + 1] = float(a.IsInRing())
        x[i, off + 2] = float(a.GetFormalCharge())
    adj = np.zeros((N_BOND_TYPES, n, n), dtype=np.float32)
    types = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    for b in mol.GetBonds():
        t = types.get(b.GetBondType(), 0)
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[t, u, v] = adj[t, v, u] = 1
    return x, adj


def pair_features(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    adj_any: np.ndarray,
    h_a: int,
    h_b: int,
    depth_a: int,
    depth_b: int,
    mass_a: float,
    mass_b: float,
    ce: float,
) -> np.ndarray:
    """Hand features of a pair: H shifts, depths, log masses, cut-bond counts, size shares, CE."""
    n = len(mask_a)
    cuts_a = float(adj_any[mask_a][:, ~mask_a].sum()) if mask_a.any() and (~mask_a).any() else 0.0
    cuts_b = float(adj_any[mask_b][:, ~mask_b].sum()) if mask_b.any() and (~mask_b).any() else 0.0
    return np.array(
        [
            h_a,
            h_b,
            depth_a,
            depth_b,
            np.log(max(mass_a, 1.0)),
            np.log(max(mass_b, 1.0)),
            cuts_a,
            cuts_b,
            mask_a.mean(),
            mask_b.mean(),
            (mask_a & mask_b).sum() / n,
            ce / 100.0 if ce >= 0 else -1.0,
        ],
        dtype=np.float32,
    )


class GINLayer(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.edge = nn.Parameter(torch.randn(N_BOND_TYPES, hidden) * 0.1)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h (B, N, H); adj (B, T, N, N). Messages carry a learned per-bond-type bias.
        msg = torch.einsum("btij,bjh->bih", adj, h)
        msg = msg + torch.einsum("btij,th->bih", adj, self.edge)
        return self.norm(h + self.mlp(h + msg))


class PropensityModel(nn.Module):
    def __init__(self, cfg: PropensityConfig = PropensityConfig()):
        super().__init__()
        self.cfg = cfg
        hd = cfg.hidden
        self.embed = nn.Linear(N_ATOM_FEAT, hd)
        self.layers = nn.ModuleList([GINLayer(hd, cfg.dropout) for _ in range(cfg.layers)])
        self.adduct = nn.Embedding(cfg.n_adducts, 16)
        self.readout = nn.Sequential(
            nn.Linear(4 * hd + N_PAIR_FEAT + 16, hd),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hd, hd // 2),
            nn.GELU(),
            nn.Linear(hd // 2, 1),
        )

    def encode(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """x (B, N, F), adj (B, T, N, N), node_mask (B, N) -> node embeddings (B, N, H)."""
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, adj)
        return h * node_mask.unsqueeze(-1)

    @staticmethod
    def _pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mean over masked atoms (mask (B, P, N) float), (B, P, H)
        s = torch.einsum("bpn,bnh->bph", mask, h)
        return s / mask.sum(-1, keepdim=True).clamp(min=1.0)

    def _g(self, h, node_mask, ma, mb, pf, add):
        pa, pb = self._pool(h, ma), self._pool(h, mb)
        pab = self._pool(h, ma * mb)
        pall = self._pool(h, node_mask.unsqueeze(1).expand_as(ma))
        z = torch.cat(
            [pa, pb, pab, pall, pf, self.adduct(add).unsqueeze(1).expand(-1, ma.shape[1], -1)], -1
        )
        return self.readout(z).squeeze(-1)  # (B, P)

    def forward(self, x, adj, node_mask, mask_a, mask_b, pair_feat, adduct):
        """Returns predicted log(area_A / area_B), shape (B, P). pair_feat has A's features first;
        the swapped evaluation swaps the per-fragment columns."""
        h = self.encode(x, adj, node_mask)
        pf_swapped = pair_feat.clone()
        for i, j in ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)):
            pf_swapped[..., i], pf_swapped[..., j] = pair_feat[..., j], pair_feat[..., i]
        g_ab = self._g(h, node_mask, mask_a, mask_b, pair_feat, adduct)
        g_ba = self._g(h, node_mask, mask_b, mask_a, pf_swapped, adduct)
        return 0.5 * (g_ab - g_ba)


__all__ = [
    "MAX_ATOMS",
    "N_PAIR_FEAT",
    "PropensityConfig",
    "PropensityModel",
    "mol_graph",
    "pair_features",
]

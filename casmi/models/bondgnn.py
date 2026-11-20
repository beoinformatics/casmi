"""Bond-stability GNN: a cleavage barrier and plateau per bond from its molecular neighbourhood.

User idea (2026-11-20, plan_formula_density 1e): replace the bond-key table (casmi.bondtable,
radius-1 chemistry) by a GNN over the whole heavy-atom graph. The physics stays fixed; only the
two per-bond quantities the table fits are learned:

    q_b(x) = s_b (1 - exp(-A_kind exp(-E_b / x)))      x = energy per vibrational mode (meV)

E_b barrier, s_b plateau (charge retention / detection), A_kind global (bridge / ring). An event
is observed with probability c_kind + (1 - c_kind) q, q = q_b for a bridge bond and q_i q_j for a
ring opened by bonds i and j (two breaks multiply). Training: binomial NLL on the per-molecule
counts of scripts/build_bond_events.py (scripts/train_bond_gnn.py).

In the physics scorer a fragment's weight is the product over its boundary bonds of q_b
(BondGNNScorer.bond_p), so a ring opening weighs q_i q_j there too.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch import nn

from casmi.models.propensity import MAX_ATOMS, N_ATOM_FEAT, N_BOND_TYPES, GINLayer, mol_graph

BOND_TYPES = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
}


@dataclass(frozen=True)
class BondGNNConfig:
    d: int = 128
    layers: int = 4
    dropout: float = 0.1
    e_init: float = 20.0  # initial barrier (meV / mode)
    s_init: float = 0.4

    def to_dict(self) -> dict:
        return asdict(self)


def bond_graph(smiles: str) -> dict | None:
    """x (n, F) atom features, adj (T, n, n), bonds (E, 2) atom pairs in RDKit bond order,
    btype (E,), ring (E,) bool; None if unparsable, bond-free or > MAX_ATOMS heavy atoms."""
    g = mol_graph(smiles)
    m = Chem.MolFromSmiles(smiles) if g is not None else None
    if m is None or m.GetNumBonds() == 0:
        return None
    x, adj = g
    bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in m.GetBonds()], np.int64)
    btype = np.array([BOND_TYPES.get(b.GetBondType(), 0) for b in m.GetBonds()], np.int64)
    ring = np.array([b.IsInRing() for b in m.GetBonds()], bool)
    return {"x": x, "adj": adj, "bonds": bonds, "btype": btype, "ring": ring}


def collate(graphs: list[dict]) -> dict:
    """Pad a list of bond_graph dicts into a batch (numpy -> torch)."""
    b = len(graphs)
    n = max(g["x"].shape[0] for g in graphs)
    e = max(len(g["bonds"]) for g in graphs)
    x = np.zeros((b, n, N_ATOM_FEAT), np.float32)
    adj = np.zeros((b, N_BOND_TYPES, n, n), np.float32)
    amask = np.zeros((b, n), bool)
    bonds = np.zeros((b, e, 2), np.int64)
    btype = np.zeros((b, e), np.int64)
    ring = np.zeros((b, e), bool)
    for i, g in enumerate(graphs):
        k, m = g["x"].shape[0], len(g["bonds"])
        x[i, :k], adj[i, :, :k, :k], amask[i, :k] = g["x"], g["adj"], True
        bonds[i, :m], btype[i, :m], ring[i, :m] = g["bonds"], g["btype"], g["ring"]
    t = torch.from_numpy
    return {
        "x": t(x),
        "adj": t(adj),
        "amask": t(amask),
        "bonds": t(bonds),
        "btype": t(btype),
        "ring": t(ring),
    }


class BondGNN(nn.Module):
    def __init__(self, cfg: BondGNNConfig = BondGNNConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.atom_in = nn.Linear(N_ATOM_FEAT, d)
        self.gnn = nn.ModuleList(GINLayer(d, cfg.dropout) for _ in range(cfg.layers))
        self.btype = nn.Embedding(N_BOND_TYPES, d)
        self.ring = nn.Embedding(2, d)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 2))
        nn.init.zeros_(self.head[2].weight)
        with torch.no_grad():
            self.head[2].bias.copy_(
                torch.tensor([math.log(cfg.e_init), math.log(cfg.s_init / (1 - cfg.s_init))])
            )
        # per kind (0 bridge, 1 ring): log A and chance floor logit(c)
        self.log_a = nn.Parameter(torch.zeros(2))
        self.logit_c = nn.Parameter(torch.full((2,), math.log(0.03 / 0.97)))

    def forward(self, mb: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (E (B, Emax) barrier, s (B, Emax) plateau) per bond."""
        h = self.atom_in(mb["x"])
        for layer in self.gnn:
            h = layer(h, mb["adj"]) * mb["amask"].unsqueeze(-1)
        bi = torch.arange(h.shape[0], device=h.device)[:, None]
        hu, hv = h[bi, mb["bonds"][..., 0]], h[bi, mb["bonds"][..., 1]]
        z = self.btype(mb["btype"]) + self.ring(mb["ring"].long())
        out = self.head(torch.cat([hu + hv, hu * hv, z], -1))
        return out[..., 0].exp(), torch.sigmoid(out[..., 1])

    def q(self, e: torch.Tensor, s: torch.Tensor, x: torch.Tensor, kind: torch.Tensor):
        """Cleavage probability within the observation window at energy per mode x."""
        return s * (1 - torch.exp(-torch.exp(self.log_a[kind] - e / x)))


class BondGNNScorer:
    """Inference: per-bond barrier / plateau of a molecule (cached), p_b at any energy."""

    def __init__(self, path: str, device: str = "cpu", cache_size: int = 4096):
        cfg = json.loads((Path(path) / "config.json").read_text())["model"]
        self.model = BondGNN(BondGNNConfig(**cfg))
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location=device))
        self.model.eval()
        self.log_a = self.model.log_a.detach().cpu().numpy()
        self._cache: dict = {}
        self.cache_size = cache_size

    @torch.no_grad()
    def params(self, smiles: str):
        """(E (n_bonds,), s (n_bonds,), ring (n_bonds,)) or None."""
        if smiles in self._cache:
            return self._cache[smiles]
        g = bond_graph(smiles)
        out = None
        if g is not None:
            e, s = self.model(collate([g]))
            out = (e[0].numpy().astype(float), s[0].numpy().astype(float), g["ring"])
        if len(self._cache) > self.cache_size:
            self._cache.clear()
        self._cache[smiles] = out
        return out

    def bond_p(self, smiles: str, x: float) -> np.ndarray | None:
        """q_b(x) per bond (ring bonds too: a ring opening's weight is q_i q_j)."""
        p = self.params(smiles)
        if p is None:
            return None
        e, s, ring = p
        la = np.where(ring, self.log_a[1], self.log_a[0])
        return s * (1 - np.exp(-np.exp(la - e / x)))


__all__ = ["MAX_ATOMS", "BondGNN", "BondGNNConfig", "BondGNNScorer", "bond_graph", "collate"]

"""Peak-family network: a piece's H-shift profile from its structure (the peak-isomer sub-challenge,
scripts/peak_profile_model.py), and its optional use inside the physics scorer.

Input per (piece, spectrum context): log1p Morgan count fingerprint of the piece string
(casmi.fragtable.identities: heavy atoms with their parent H counts, so cut atoms show) + depth,
polarity, energy group, size. Output: softmax over the 7 H shifts k = -3..3, the share of the
piece's ion intensity at each shift.

``ProfileModel`` serves the physics scorer: profiles for selected fragment rows of a
casmi.physics.FragTable, cached by (identity, polarity, energy group, depth).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch import nn

RDLogger.DisableLog("rdApp.*")
NBITS = 512
N_CONTEXT = 7
X_HIGH = 15.0  # meV per mode: energy groups unknown / below / at or above


def energy_group(x: float) -> int:
    """0 unknown, 1 below X_HIGH, 2 at or above (as scripts/peak_isomer_bench.egroup)."""
    if not np.isfinite(x):
        return 0
    return 1 if x < X_HIGH else 2


def piece_fps(idents: list[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(idents), NBITS), np.float32)
    for i, s in enumerate(idents):
        m = Chem.MolFromSmiles(s, sanitize=False)
        if m is None:
            continue
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
        out[i] = gen.GetCountFingerprintAsNumPy(m)
    return np.log1p(out)


def context(depth, pol, eg, heavy) -> np.ndarray:
    depth, pol, eg = np.asarray(depth), np.asarray(pol), np.asarray(eg, int)
    c = np.zeros((len(depth), N_CONTEXT), np.float32)
    c[:, 0] = depth == 1
    c[:, 1] = depth >= 2
    c[:, 2] = pol == "+"
    c[np.arange(len(eg)), 3 + eg] = 1
    c[:, 6] = np.asarray(heavy) / 30.0
    return c


class Net(nn.Module):
    def __init__(self, d_in: int = NBITS + N_CONTEXT, h: int = 256):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d_in, h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, 7),
        )

    def forward(self, x):
        return self.f(x)


class ProfileModel:
    """Loaded network + caches; ``profiles`` returns (n, 7) shift shares for fragment rows."""

    def __init__(self, path: str, cache_size: int = 200_000):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.gnn = ck.get("arch") == "gnn"  # PieceGNN (scripts/peak_profile_gnn.py) or MLP
        if self.gnn:
            self.net = PieceGNN(ck.get("d", 128), ck.get("layers", 4))
        else:
            if ck.get("nbits", NBITS) != NBITS:
                raise ValueError(f"profile model {path}: nbits {ck.get('nbits')} != {NBITS}")
            self.net = Net(NBITS + N_CONTEXT, ck.get("hidden", 256))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self._fp: OrderedDict = OrderedDict()
        self._prof: OrderedDict = OrderedDict()
        self.cache_size = cache_size

    def _fingerprint(self, ident: str) -> np.ndarray:
        if ident not in self._fp:
            self._fp[ident] = piece_fps([ident])[0]
            if len(self._fp) > self.cache_size:
                self._fp.popitem(last=False)
        return self._fp[ident]

    def profiles(self, idents, depth, heavy, positive: bool, eg: int) -> np.ndarray:
        pol = "+" if positive else "-"
        keys = [(s, pol, eg, int(d)) for s, d in zip(idents, depth, strict=True)]
        todo = [i for i, k in enumerate(keys) if k not in self._prof]
        if todo:
            ctx = context(
                [depth[i] for i in todo],
                [pol] * len(todo),
                [eg] * len(todo),
                [heavy[i] for i in todo],
            )
            with torch.no_grad():
                if self.gnn:
                    g = collate_graphs([piece_graph(idents[i]) for i in todo])
                    lg = self.net(g, torch.from_numpy(ctx), torch.arange(len(todo)))
                else:
                    fp = np.stack([self._fingerprint(idents[i]) for i in todo])
                    lg = self.net(torch.from_numpy(np.concatenate([fp, ctx], 1)))
                p = torch.softmax(lg, -1)
            for i, row in zip(todo, p.numpy().astype(float), strict=True):
                self._prof[keys[i]] = row
        out = np.stack([self._prof[k] for k in keys])  # before eviction: all keys present
        for k in keys:
            self._prof.move_to_end(k)
        while len(self._prof) > self.cache_size:
            self._prof.popitem(last=False)
        return out


# --- graph encoder of the piece (alternative to the fingerprint MLP) ----------------------------

ELEMS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]  # + other
BOND = {1.0: 0, 2.0: 1, 3.0: 2, 1.5: 3}
_PT = Chem.GetPeriodicTable()


def piece_graph(ident: str):
    """(atoms (n, 6) int: element, aromatic, H count, degree in the piece, open valence, in ring;
    edges (e, 2) int both directions; bonds (e, 2) int: type, in ring). Open valence = default
    valence - bond orders - H, i.e. the bonds the piece lost: it marks the cut atoms."""
    m = Chem.MolFromSmiles(ident, sanitize=False)
    if m is None or m.GetNumAtoms() == 0:
        return np.zeros((1, 6), np.int64), np.zeros((0, 2), np.int64), np.zeros((0, 2), np.int64)
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    ri = m.GetRingInfo()
    atoms = []
    for a in m.GetAtoms():
        s = a.GetSymbol()
        bo = sum(b.GetBondTypeAsDouble() for b in a.GetBonds())
        h = a.GetTotalNumHs()
        open_v = int(round(_PT.GetDefaultValence(a.GetAtomicNum()) - bo - h))
        atoms.append(
            (
                ELEMS.index(s) if s in ELEMS else len(ELEMS),
                int(a.GetIsAromatic()),
                min(h, 4),
                min(a.GetDegree(), 4),
                min(max(open_v, 0), 2),
                int(ri.NumAtomRings(a.GetIdx()) > 0),
            )
        )
    edges, bonds = [], []
    for b in m.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        t = BOND.get(b.GetBondTypeAsDouble(), 0)
        inr = int(ri.NumBondRings(b.GetIdx()) > 0)
        edges += [(u, v), (v, u)]
        bonds += [(t, inr), (t, inr)]
    return (
        np.array(atoms, np.int64),
        np.array(edges, np.int64).reshape(-1, 2),
        np.array(bonds, np.int64).reshape(-1, 2),
    )


ATOM_CARD = (len(ELEMS) + 1, 2, 5, 5, 3, 2)
BOND_CARD = (4, 2)


def collate_graphs(graphs: list) -> dict:
    """Batch of piece_graph outputs -> flat node / edge tensors with a graph index per node."""
    atoms, edges, bonds, gidx = [], [], [], []
    off = 0
    for g, (a, e, b) in enumerate(graphs):
        atoms.append(a)
        edges.append(e + off)
        bonds.append(b)
        gidx.append(np.full(len(a), g))
        off += len(a)
    return {
        "atoms": torch.from_numpy(np.concatenate(atoms)),
        "edges": torch.from_numpy(np.concatenate(edges)),
        "bonds": torch.from_numpy(np.concatenate(bonds)),
        "gidx": torch.from_numpy(np.concatenate(gidx)),
        "n": len(graphs),
    }


class PieceGNN(nn.Module):
    """Message passing over the piece's atoms and bonds; readout = sum, mean and cut-atom pool
    (atoms with open valence) + context -> 7 logits (softmax over H shifts -3..3)."""

    def __init__(self, d: int = 128, layers: int = 4, dropout: float = 0.1, out_dim: int = 7):
        super().__init__()
        self.atom_emb = nn.ModuleList(nn.Embedding(c, d) for c in ATOM_CARD)
        self.bond_emb = nn.ModuleList(
            nn.ModuleList(nn.Embedding(c, d) for c in BOND_CARD) for _ in range(layers)
        )
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            for _ in range(layers)
        )
        self.head = nn.Sequential(
            nn.Linear(3 * d + N_CONTEXT, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, out_dim),
        )

    def forward(self, g: dict, ctx: torch.Tensor, gsel: torch.Tensor) -> torch.Tensor:
        """``g``: collate_graphs batch; ``gsel`` (B,): graph of each example; ``ctx`` (B, 7)."""
        a = g["atoms"]
        h = sum(e(a[:, i]) for i, e in enumerate(self.atom_emb))
        src, dst = g["edges"][:, 0], g["edges"][:, 1]
        for emb, mlp in zip(self.bond_emb, self.mlps, strict=True):
            eb = sum(e(g["bonds"][:, i]) for i, e in enumerate(emb))
            msg = torch.zeros_like(h).index_add_(0, dst, torch.relu(h[src] + eb))
            h = h + mlp(h + msg)
        n, gi = g["n"], g["gidx"]
        cnt = torch.zeros(n).index_add_(0, gi, torch.ones(len(gi))).clamp(min=1)[:, None]
        s = torch.zeros(n, h.shape[1]).index_add_(0, gi, h)
        cut = (a[:, 4] > 0).float()[:, None]
        c = torch.zeros(n, h.shape[1]).index_add_(0, gi, h * cut)
        cc = torch.zeros(n).index_add_(0, gi, cut[:, 0]).clamp(min=1)[:, None]
        pooled = torch.cat([s / 10.0, s / cnt, c / cc], 1)
        return self.head(torch.cat([pooled[gsel], ctx], 1))


class GraphStore:
    """Many piece graphs as flat arrays (atoms int8, edges int32, offsets): small in memory."""

    def __init__(self, idents):
        atoms, edges, bonds, na, ne = [], [], [], [], []
        for s in idents:
            a, e, b = piece_graph(s)
            atoms.append(a.astype(np.int8))
            edges.append(e.astype(np.int32))
            bonds.append(b.astype(np.int8))
            na.append(len(a))
            ne.append(len(e))
        self.atoms = np.concatenate(atoms)
        self.edges = np.concatenate(edges) if edges else np.zeros((0, 2), np.int32)
        self.bonds = np.concatenate(bonds) if bonds else np.zeros((0, 2), np.int8)
        self.a_off = np.concatenate([[0], np.cumsum(na)])
        self.e_off = np.concatenate([[0], np.cumsum(ne)])

    def __len__(self) -> int:
        return len(self.a_off) - 1

    def batch(self, idx) -> dict:
        """collate_graphs for graphs ``idx`` (edges re-indexed to the batch)."""
        graphs = []
        for i in idx:
            a0, a1, e0, e1 = self.a_off[i], self.a_off[i + 1], self.e_off[i], self.e_off[i + 1]
            graphs.append(
                (
                    self.atoms[a0:a1].astype(np.int64),
                    self.edges[e0:e1].astype(np.int64),
                    self.bonds[e0:e1].astype(np.int64),
                )
            )
        return collate_graphs(graphs)

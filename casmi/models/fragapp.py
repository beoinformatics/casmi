"""Parent-aware fragment appearance model (user, 2026-11-21): a graph network over the whole
molecule; the query fragment enters as a membership slot; the readout is the probability that
the fragment is seen in a spectrum.

Message passing runs once per molecule (atom and bond features as usual); the slot enters at the
readout, so one pass serves every fragment of the molecule (the design of casmi/models/
propensity.py). Readout per fragment: mean and sum of the atom states over the fragment, mean
over its cut atoms (fragment atoms bonded to an atom outside), mean over the atoms across the cut
(outside atoms bonded to the fragment: the charge competitor), mean over everything outside, mean
over the molecule; plus context: depth, polarity, energy per mode (log, unknown flag), fragment /
molecule size. Output: one logit.
"""

from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem
from torch import nn

ELEMS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
ATOM_CARD = (len(ELEMS) + 1, 2, 5, 6, 2, 3)  # element, aromatic, H, degree, ring, charge sign
BOND_CARD = (4, 2, 2)  # type, ring, conjugated
BOND = {1.0: 0, 2.0: 1, 3.0: 2, 1.5: 3}
N_CTX = 8


def mol_graph(smiles: str):
    """(atoms (n, 6), edges (e, 2) both directions, bonds (e, 3), adjacency (n, n) bool) or None."""
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumAtoms() == 0:
        return None
    atoms = np.array(
        [
            (
                ELEMS.index(a.GetSymbol()) if a.GetSymbol() in ELEMS else len(ELEMS),
                int(a.GetIsAromatic()),
                min(a.GetTotalNumHs(), 4),
                min(a.GetDegree(), 5),
                int(a.IsInRing()),
                int(np.sign(a.GetFormalCharge())) + 1,
            )
            for a in m.GetAtoms()
        ],
        np.int64,
    )
    e, b = [], []
    n = m.GetNumAtoms()
    adj = np.zeros((n, n), bool)
    for bd in m.GetBonds():
        u, v = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        f = (BOND.get(bd.GetBondTypeAsDouble(), 0), int(bd.IsInRing()), int(bd.GetIsConjugated()))
        e += [(u, v), (v, u)]
        b += [f, f]
        adj[u, v] = adj[v, u] = True
    return (
        atoms,
        np.array(e, np.int64).reshape(-1, 2),
        np.array(b, np.int64).reshape(-1, 3),
        adj,
    )


def fragment_masks(adj: np.ndarray, atom_lists) -> np.ndarray:
    """(r, 4, n) float: fragment, cut atoms, atoms across the cut, outside."""
    n = adj.shape[0]
    r = len(atom_lists)
    frag = np.zeros((r, n), bool)
    for i, a in enumerate(atom_lists):
        frag[i, a] = True
    a_ = adj.astype(np.float32)
    touches_out = (~frag).astype(np.float32) @ a_ > 0  # atom has a neighbour outside the fragment
    touches_in = frag.astype(np.float32) @ a_ > 0  # atom has a neighbour inside the fragment
    cut = frag & touches_out
    across = ~frag & touches_in
    return np.stack([frag, cut, across, ~frag], 1).astype(np.float32)


def context(depth, positive, x, frac) -> np.ndarray:
    depth, x = np.asarray(depth), np.asarray(x, float)
    c = np.zeros((len(depth), N_CTX), np.float32)
    c[:, 0] = depth == 1
    c[:, 1] = depth >= 2
    c[:, 2] = np.asarray(positive, bool)
    known = np.isfinite(x)
    c[:, 3] = known
    c[:, 4] = np.where(known, np.log1p(np.nan_to_num(x, nan=0.0)) / 4.0, 0.0)
    c[:, 5] = np.asarray(frac, float)
    c[:, 6] = c[:, 5] ** 2
    c[:, 7] = 1.0
    return c


class FragAppearance(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, dropout: float = 0.1):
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
            nn.Linear(7 * d + N_CTX, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def atom_states(self, atoms, edges, bonds) -> torch.Tensor:
        h = sum(e(atoms[:, i]) for i, e in enumerate(self.atom_emb))
        src, dst = edges[:, 0], edges[:, 1]
        for emb, mlp in zip(self.bond_emb, self.mlps, strict=True):
            eb = sum(e(bonds[:, i]) for i, e in enumerate(emb))
            msg = torch.zeros_like(h).index_add_(0, dst, torch.relu(h[src] + eb))
            h = h + mlp(h + msg)
        return h

    def readout(self, h: torch.Tensor, masks: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """``h`` (n, d) one molecule; ``masks`` (r, 4, n); ``ctx`` (r, N_CTX) -> (r,) logits."""
        cnt = masks.sum(2, keepdim=True).clamp(min=1)  # (r, 4, 1)
        pooled = torch.einsum("rkn,nd->rkd", masks, h)
        mean = pooled / cnt
        mol = h.mean(0, keepdim=True).expand(len(masks), -1)
        feats = torch.cat(
            [
                mean[:, 0],
                pooled[:, 0] / 10.0,
                mean[:, 1],
                mean[:, 2],
                mean[:, 3],
                mol,
                mean[:, 0] - mol,
                ctx,
            ],
            1,
        )
        return self.head(feats)[:, 0]


class SlotAppearance(FragAppearance):
    """Learned readout (user, 2026-11-21: no hand-made cut-atom groups): after the shared trunk,
    every atom gets a learned inside / outside embedding of the query fragment and ``slot_layers``
    more message-passing layers run per fragment (dense, (r, n, d)); attention pooling over the
    inside and the outside atoms separately; plus context -> logit."""

    def __init__(self, d: int = 128, layers: int = 3, slot_layers: int = 2, dropout: float = 0.1):
        super().__init__(d, layers, dropout)
        self.slot = nn.Embedding(2, d)
        self.slot_mlps = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            for _ in range(slot_layers)
        )
        self.att = nn.ModuleList(nn.Linear(d, 1) for _ in range(2))
        self.head = nn.Sequential(
            nn.Linear(3 * d + N_CTX, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def readout(self, h, masks, ctx, adj=None):
        """``masks`` (r, 4, n): only channel 0 (inside) is used; ``adj`` (n, n) float."""
        inside = masks[:, 0]  # (r, n)
        z = h[None] + self.slot(inside.long())  # (r, n, d)
        for mlp in self.slot_mlps:
            z = z + mlp(z + torch.relu(torch.einsum("nm,rmd->rnd", adj, z)))
        pooled = []
        for k, m in enumerate((inside, 1 - inside)):
            s = self.att[k](z)[..., 0].masked_fill(m == 0, -1e9)
            a = torch.softmax(s, 1) * (m.sum(1, keepdim=True) > 0)
            pooled.append(torch.einsum("rn,rnd->rd", a, z))
        mol = h.mean(0, keepdim=True).expand(len(masks), -1)
        return self.head(torch.cat([*pooled, mol, ctx], 1))[:, 0]


# --- batched (dense, padded) readouts: many molecules per step ---------------------------------


def pad_states(h: torch.Tensor, n_atoms: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenated atom states (sum n, d) -> (M, n_max, d) and a validity mask (M, n_max)."""
    n_max = max(n_atoms)
    out = h.new_zeros(len(n_atoms), n_max, h.shape[1])
    valid = h.new_zeros(len(n_atoms), n_max)
    off = 0
    for i, n in enumerate(n_atoms):
        out[i, :n] = h[off : off + n]
        valid[i, :n] = 1
        off += n
    return out, valid


def dense_masks(frag: torch.Tensor, valid: torch.Tensor, adj: torch.Tensor):
    """frag (M, R, n), valid (M, n), adj (M, n, n) -> fragment, cut, across, outside (M, R, n)."""
    out = (1 - frag) * valid[:, None]
    cut = frag * (torch.bmm(out, adj) > 0)
    across = out * (torch.bmm(frag, adj) > 0)
    return frag, cut, across, out


def readout_groups_dense(net: FragAppearance, hp, valid, adj, frag, ctx):
    """FragAppearance readout for (M, R) fragments at once -> (M, R) logits."""
    f, cut, across, out = dense_masks(frag, valid, adj)
    pooled = [torch.einsum("mrn,mnd->mrd", m, hp) for m in (f, cut, across, out)]
    cnt = [m.sum(2, keepdim=True).clamp(min=1) for m in (f, cut, across, out)]
    mol = ((hp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True))[:, None]
    mol = mol.expand(-1, frag.shape[1], -1)
    mean_f = pooled[0] / cnt[0]
    feats = torch.cat(
        [
            mean_f,
            pooled[0] / 10.0,
            pooled[1] / cnt[1],
            pooled[2] / cnt[2],
            pooled[3] / cnt[3],
            mol,
            mean_f - mol,
            ctx,
        ],
        2,
    )
    return net.head(feats)[..., 0]


def readout_slot_dense(net: SlotAppearance, hp, valid, adj, frag, ctx):
    """SlotAppearance readout for (M, R) fragments at once -> (M, R) logits."""
    v = valid[:, None, :, None]  # (M, 1, n, 1)
    z = (hp[:, None] + net.slot(frag.long())) * v  # (M, R, n, d)
    for mlp in net.slot_mlps:
        z = (z + mlp(z + torch.relu(torch.einsum("mnk,mrkd->mrnd", adj, z)))) * v
    pooled = []
    for k, m in enumerate((frag * valid[:, None], (1 - frag) * valid[:, None])):
        s = net.att[k](z)[..., 0].masked_fill(m == 0, -1e9)
        a = torch.softmax(s, 2) * (m.sum(2, keepdim=True) > 0)
        pooled.append(torch.einsum("mrn,mrnd->mrd", a, z))
    mol = ((hp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True))[:, None]
    mol = mol.expand(-1, frag.shape[1], -1)
    return net.head(torch.cat([*pooled, mol, ctx], 2))[..., 0]


# --- breakdown curves (user, 2026-11-21): each fragment rises and falls with collision energy --


class CurveAppearance(FragAppearance):
    """Parent-aware network whose head gives, per fragment, a breakdown curve over log energy
    instead of one probability: log strength = h - ((log x - mu) / w)^2 (an upside-down parabola
    in log strength, a bell curve in strength), plus h_unknown for spectra without an energy.
    Energy is NOT a head input (context column 4 is zeroed): it acts only through the curve.
    Strengths are turned into intensity shares per spectrum by a softmax over the molecule's
    fragments plus one learned 'unexplained' slot (one shared intensity budget)."""

    def __init__(self, d: int = 128, layers: int = 4, dropout: float = 0.1):
        super().__init__(d, layers, dropout)
        self.head[-1] = nn.Linear(d, 4)  # h, mu, log w, h_unknown
        self.other = nn.Parameter(torch.tensor(0.0))  # logit of the unexplained intensity
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([0.0, 2.5, 0.3, -0.5]))

    @staticmethod
    def curve(out: torch.Tensor, logx: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """``out`` (..., 4) head output; ``logx`` log energy per mode; -> log strength."""
        h, mu, logw, h_unk = out.unbind(-1)
        w = torch.exp(logw).clamp(min=0.05)
        lk = h - ((logx - mu) / w) ** 2
        return torch.where(known, lk, h_unk)


def readout_curve_dense(net: CurveAppearance, hp, valid, adj, frag, ctx, logx, known):
    """Like readout_groups_dense, but returns (M, R) log strengths from the breakdown curves."""
    ctx = ctx.clone()
    ctx[..., 3:5] = 0  # energy only through the curve
    f, cut, across, out = dense_masks(frag, valid, adj)
    pooled = [torch.einsum("mrn,mnd->mrd", m, hp) for m in (f, cut, across, out)]
    cnt = [m.sum(2, keepdim=True).clamp(min=1) for m in (f, cut, across, out)]
    mol = ((hp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True))[:, None]
    mol = mol.expand(-1, frag.shape[1], -1)
    mean_f = pooled[0] / cnt[0]
    feats = torch.cat(
        [
            mean_f,
            pooled[0] / 10.0,
            pooled[1] / cnt[1],
            pooled[2] / cnt[2],
            pooled[3] / cnt[3],
            mol,
            mean_f - mol,
            ctx,
        ],
        2,
    )
    return net.curve(net.head(feats), logx, known)


SPD_MAX = 12  # shortest-path distances >= this share one bias; SPD_MAX + 1 = other molecule


def shortest_paths(edges: torch.Tensor, n: int) -> torch.Tensor:
    """Bond distances (n, n) long for a concatenated batch of molecules (edges (e, 2), both
    directions), clipped at SPD_MAX; atoms that cannot reach each other (different molecules, or
    disconnected parts of one) get SPD_MAX + 1. Sparse BFS: one sparse matmul per hop."""
    dev = edges.device
    dist = torch.full((n, n), SPD_MAX + 1, dtype=torch.long, device=dev)
    if n == 0:
        return dist
    reach = torch.eye(n, device=dev)
    dist.fill_diagonal_(0)
    if len(edges):
        a = torch.sparse_coo_tensor(edges.t(), torch.ones(len(edges), device=dev), (n, n))
        for hop in range(1, n):
            new = ((torch.sparse.mm(a, reach) > 0) & (reach == 0))
            if not new.any():
                break
            dist[new] = min(hop, SPD_MAX)
            reach = reach + new.float()
    return dist


class GlobalAtomBlock(nn.Module):
    """Graphormer-style layer (plan_graphormer_lp.md): every atom attends to every atom of its
    molecule; scores get a learned per-head bias for the shortest-path distance; other molecules
    of the batch are masked. Pre-LayerNorm; the attention output and the FFN's last layer are
    zero-initialised, so a new block is the identity (a warm start reproduces the old network)."""

    def __init__(self, d: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.dist_bias = nn.Embedding(SPD_MAX + 1, heads)
        nn.init.zeros_(self.dist_bias.weight)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * d, d))  # fmt: skip
        self.drop = nn.Dropout(dropout)
        for lin in (self.out, self.ffn[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, h: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        q, k, v = self.qkv(self.ln1(h)).view(n, 3, self.h, self.dh).unbind(1)  # (n, H, dh)
        s = torch.einsum("ihc,jhc->hij", q, k) / self.dh**0.5
        other = dist > SPD_MAX
        s = s + self.dist_bias(dist.clamp(max=SPD_MAX)).permute(2, 0, 1)
        s = s.masked_fill(other[None], float("-inf"))
        att = self.drop(torch.softmax(s, -1))
        h = h + self.out(torch.einsum("hij,jhc->ihc", att, v).reshape(n, -1))
        return h + self.ffn(self.ln2(h))


class CurveCombAppearance(CurveAppearance):
    """One trunk, two heads (user, 2026-11-21): the breakdown curve (as CurveAppearance; energy
    only through the curve) and a comb head giving the shares of the fragment's ion at H shifts
    -3..3 (7 logits; this head does see the energy, since combs change with it).
    ``global_layers`` > 0 (30 Nov, plan_graphormer_lp.md): Graphormer-style atom-atom attention
    after the local message passing, before any fragment pooling."""

    def __init__(
        self,
        d: int = 128,
        layers: int = 4,
        dropout: float = 0.1,
        int_att: bool = False,
        global_layers: int = 0,
        global_heads: int = 8,
    ):
        super().__init__(d, layers, dropout)
        self.global_layers = global_layers
        self.glob = nn.ModuleList(
            GlobalAtomBlock(d, global_heads, dropout) for _ in range(global_layers)
        )
        # int_att (user, 2026-11-24): attention over the fragment's cut atoms and the atoms across
        # the cut, queried by the fragment summary, added to the INTENSITY head's input through a
        # zero-initialised projection (at init the model is exactly the plain one)
        self.int_att = int_att
        if int_att:
            self.int_q, self.int_k, self.int_v = (nn.Linear(d, d, bias=False) for _ in range(3))
            self.int_proj = nn.Linear(2 * d, self.head[0].in_features)
            nn.init.zeros_(self.int_proj.weight)
            nn.init.zeros_(self.int_proj.bias)
        self.comb = nn.Sequential(
            nn.Linear(7 * d + N_CTX, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 7),
        )

    def atom_states(self, atoms, edges, bonds) -> torch.Tensor:
        h = super().atom_states(atoms, edges, bonds)
        if self.global_layers:
            dist = shortest_paths(edges, h.shape[0])
            for blk in self.glob:
                h = blk(h, dist)
        return h


def readout_curve_comb_dense(net, hp, valid, adj, frag, ctx, logx, known):
    """(log strength (M, R), comb logits (M, R, 7))."""
    f, cut, across, out = dense_masks(frag, valid, adj)
    pooled = [torch.einsum("mrn,mnd->mrd", m, hp) for m in (f, cut, across, out)]
    cnt = [m.sum(2, keepdim=True).clamp(min=1) for m in (f, cut, across, out)]
    mol = ((hp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True))[:, None]
    mol = mol.expand(-1, frag.shape[1], -1)
    mean_f = pooled[0] / cnt[0]
    base = torch.cat(
        [
            mean_f,
            pooled[0] / 10.0,
            pooled[1] / cnt[1],
            pooled[2] / cnt[2],
            pooled[3] / cnt[3],
            mol,
            mean_f - mol,
        ],
        2,
    )
    ctx_curve = ctx.clone()
    ctx_curve[..., 3:5] = 0  # the curve sees energy only through its parabola
    head_in = torch.cat([base, ctx_curve], 2)
    if getattr(net, "int_att", False):
        a_cut = cut_attention(net, mean_f, hp, cut, "int")
        a_across = cut_attention(net, mean_f, hp, across, "int")
        head_in = head_in + net.int_proj(torch.cat([a_cut, a_across], 2))
    ls = net.curve(net.head(head_in), logx, known)
    return ls, net.comb(torch.cat([base, ctx], 2))


# adduct input (user, 2026-11-22): one-hot over the test adducts, appended to the context
from casmi.chem import TEST_ADDUCTS  # noqa: E402

N_ADDUCT = len(TEST_ADDUCTS)
ADDUCT_CODE = {a: i for i, a in enumerate(TEST_ADDUCTS)}
# instrument input (user, 2026-11-22): the same nominal eV deposits different energies
from casmi.models.featurize import INSTRUMENTS  # noqa: E402

N_INST = len(INSTRUMENTS)
INST_CODE = {f: i for i, f in enumerate(INSTRUMENTS)}
HETERO = [ELEMS.index(e) for e in ("N", "O", "S")]


class CurveCombAdductAppearance(CurveCombAppearance):
    """CurveCombAppearance that also sees the adduct (one-hot, appended to the context of both
    heads) and has a third head, the carrier: per fragment, the logit that its ion keeps the
    adduct's cation / anion (Na+, K+, Cl-; casmi.fragtable.CARRIERS) instead of the proton.
    The carrier head is used only for adducts with two carriers."""

    def __init__(
        self,
        d: int = 128,
        layers: int = 4,
        dropout: float = 0.1,
        carrier_hidden: int = 0,
        carrier_dropout: float = 0.0,
        comb_v2: bool = False,
        comb_hidden: int = 0,
        comb_dropout: float = 0.1,
        instruments: bool = False,
        carrier_v2: bool = False,
    ):
        super().__init__(d, layers, dropout)
        self.instruments = instruments
        n_in = 7 * d + N_CTX + N_ADDUCT + (N_INST if instruments else 0)
        self.head[0] = nn.Linear(n_in, 2 * d)
        self.comb[0] = nn.Linear(n_in, 2 * d)
        self.comb_v2 = comb_v2
        if comb_v2:
            # comb head v2 (user, 2026-11-22: organ-pipe combs, early overfitting): attention over
            # the cut atoms on both sides of the cut (which H can move), a smaller, dropout-
            # regularised MLP, and only physically possible H shifts (masked in the readout)
            ch = comb_hidden or d
            self.comb_q = nn.Linear(d, d)
            self.comb_k = nn.Linear(d, d)
            self.comb_v = nn.Linear(d, d)
            self.comb = nn.Sequential(
                nn.Dropout(comb_dropout),
                nn.Linear(n_in + 2 * d, ch),
                nn.GELU(),
                nn.Dropout(comb_dropout),
                nn.Linear(ch, 7),
            )
        # few targets (Na/K/Cl clean pieces only): a small, dropout-regularised head overfits
        # less (2026-11-22: the full-width head overfitted from epoch 8 on); 0 = width d
        ch = carrier_hidden or d
        self.carrier_v2 = carrier_v2
        if carrier_v2:
            # carrier head v2 (user, 2026-11-22): attention over the fragment's N/O/S atoms, the
            # lone-pair acceptors that bind Na+/K+ and the donors (OH, NH) - not only at the cut
            self.car_q = nn.Linear(d, d)
            self.car_k = nn.Linear(d, d)
            self.car_v = nn.Linear(d, d)
        self.carrier = nn.Sequential(
            nn.Dropout(carrier_dropout),
            nn.Linear(n_in + (d if carrier_v2 else 0), ch),
            nn.GELU(),
            nn.Linear(ch, 1),
        )


def adduct_onehot(codes) -> torch.Tensor:
    """(...,) adduct codes (``ADDUCT_CODE``; -1 none) -> (..., N_ADDUCT) float one-hot."""
    codes = torch.as_tensor(codes).long()
    oh = torch.zeros(*codes.shape, N_ADDUCT, device=codes.device)
    ok = codes >= 0
    oh[ok] = torch.nn.functional.one_hot(codes[ok], N_ADDUCT).float()
    return oh


def cut_attention(net, q, hp, mask, prefix: str = "comb") -> torch.Tensor:
    """Attention pooling of atom states ``hp`` (M, n, d) over the atoms in ``mask`` (M, R, n),
    queried per fragment by ``q`` (M, R, d) with ``net.<prefix>_q/_k/_v``; fragments without
    such atoms get zeros."""
    k, v = getattr(net, f"{prefix}_k")(hp), getattr(net, f"{prefix}_v")(hp)
    sc = torch.einsum("mrd,mnd->mrn", getattr(net, f"{prefix}_q")(q), k) / k.shape[-1] ** 0.5
    sc = sc.masked_fill(mask <= 0, -1e4)
    att = torch.softmax(sc, -1) * (mask > 0)
    att = att / att.sum(-1, keepdim=True).clamp(min=1e-9)
    return torch.einsum("mrn,mnd->mrd", att, v)


def allowed_shifts(frag, cut, across, out, adj, hcnt) -> torch.Tensor:
    """(M, R, 7) bool: H shift k = -3..3 possible for the fragment. -1..+1 always; beyond that
    it can lose at most the H within 2 bonds of the cut on its own side and gain at most those
    on the other side (capped at 3). Checked on 3,000 clean pieces (2026-11-22): blocks +-2/+-3
    for 29-58 % of pieces and 6.3 % of the observed comb intensity (H on the cut atoms alone
    would block 50 %: H also comes from further away)."""
    near_in = ((cut + torch.bmm(cut, adj) * frag) > 0).float()  # cut atoms + their fragment nbrs
    near_out = ((across + torch.bmm(across, adj) * out) > 0).float()
    h_out = torch.einsum("mrn,mn->mr", near_in, hcnt).clamp(max=3)  # H the fragment can give
    h_in = torch.einsum("mrn,mn->mr", near_out, hcnt).clamp(max=3)  # H it can take
    ks = torch.arange(-3, 4, device=cut.device)
    ok = (ks >= -h_out[..., None]) & (ks <= h_in[..., None])
    return ok | (ks.abs() <= 1)


def readout_adduct_dense(net, hp, valid, adj, frag, ctx, logx, known, afeat=None):
    """As readout_curve_comb_dense with ``ctx`` = context + adduct one-hot (+ instrument
    one-hot) -> (log strength (M, R), comb logits (M, R, 7), carrier logit (M, R)). Comb head v2
    and carrier head v2 also need ``afeat`` (M, n, 6): the atom features of mol_graph (element,
    aromatic, H count, ...); impossible H shifts get logit -1e4."""
    f, cut, across, out = dense_masks(frag, valid, adj)
    pooled = [torch.einsum("mrn,mnd->mrd", m, hp) for m in (f, cut, across, out)]
    cnt = [m.sum(2, keepdim=True).clamp(min=1) for m in (f, cut, across, out)]
    mol = ((hp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True))[:, None]
    mol = mol.expand(-1, frag.shape[1], -1)
    mean_f = pooled[0] / cnt[0]
    base = torch.cat(
        [
            mean_f,
            pooled[0] / 10.0,
            pooled[1] / cnt[1],
            pooled[2] / cnt[2],
            pooled[3] / cnt[3],
            mol,
            mean_f - mol,
        ],
        2,
    )
    ctx_curve = ctx.clone()
    ctx_curve[..., 3:5] = 0  # the curve sees energy only through its parabola
    ls = net.curve(net.head(torch.cat([base, ctx_curve], 2)), logx, known)
    full = torch.cat([base, ctx], 2)
    if getattr(net, "comb_v2", False):
        a_cut = cut_attention(net, mean_f, hp, cut)
        a_across = cut_attention(net, mean_f, hp, across)
        cl = net.comb(torch.cat([full, a_cut, a_across], 2))
        if afeat is not None:
            hcnt = afeat[..., 2].float()
            cl = cl.masked_fill(~allowed_shifts(f, cut, across, out, adj, hcnt), -1e4)
    else:
        cl = net.comb(full)
    if getattr(net, "carrier_v2", False):
        het = torch.isin(afeat[..., 0], torch.tensor(HETERO, device=afeat.device)).float()
        a_het = cut_attention(net, mean_f, hp, f * het[:, None, :], prefix="car")
        car = net.carrier(torch.cat([full, a_het], 2))
    else:
        car = net.carrier(full)
    return ls, cl, car[..., 0]


class CurveCombV2Appearance(CurveCombAppearance):
    """v6 (user, 2026-11-23): CurveCombAppearance (no adduct input, no carrier) with the comb
    head v2 of the adduct models (cut-atom attention, allowed H shifts, small dropout MLP) and,
    for the comb only, the instrument one-hot. Trunk and curve head are those of the plain model
    (same shapes), so a plain checkpoint warm-starts them and they can stay frozen."""

    def __init__(
        self,
        d: int = 128,
        layers: int = 4,
        dropout: float = 0.1,
        comb_hidden: int = 0,
        comb_dropout: float = 0.3,
        instruments: bool = False,
    ):
        super().__init__(d, layers, dropout)
        self.instruments = instruments
        self.comb_v2 = True
        n_in = 7 * d + N_CTX + (N_INST if instruments else 0)
        ch = comb_hidden or d
        self.comb_q = nn.Linear(d, d)
        self.comb_k = nn.Linear(d, d)
        self.comb_v = nn.Linear(d, d)
        self.comb = nn.Sequential(
            nn.Dropout(comb_dropout),
            nn.Linear(n_in + 2 * d, ch),
            nn.GELU(),
            nn.Dropout(comb_dropout),
            nn.Linear(ch, 7),
        )


def readout_comb_v2_dense(net, hp, valid, adj, frag, ctx, logx, known, afeat=None):
    """CurveCombV2Appearance: ``ctx`` = context (+ instrument one-hot, comb only) ->
    (log strength (M, R), comb logits (M, R, 7)); impossible H shifts get logit -1e4 when the
    atom features ``afeat`` (M, n, 6) are given. The curve is computed exactly as in
    readout_curve_comb_dense (same features, context without the instrument)."""
    f, cut, across, out = dense_masks(frag, valid, adj)
    pooled = [torch.einsum("mrn,mnd->mrd", m, hp) for m in (f, cut, across, out)]
    cnt = [m.sum(2, keepdim=True).clamp(min=1) for m in (f, cut, across, out)]
    mol = ((hp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True))[:, None]
    mol = mol.expand(-1, frag.shape[1], -1)
    mean_f = pooled[0] / cnt[0]
    base = torch.cat(
        [
            mean_f,
            pooled[0] / 10.0,
            pooled[1] / cnt[1],
            pooled[2] / cnt[2],
            pooled[3] / cnt[3],
            mol,
            mean_f - mol,
        ],
        2,
    )
    ctx_curve = ctx[..., :N_CTX].clone()
    ctx_curve[..., 3:5] = 0  # the curve sees energy only through its parabola
    ls = net.curve(net.head(torch.cat([base, ctx_curve], 2)), logx, known)
    a_cut = cut_attention(net, mean_f, hp, cut)
    a_across = cut_attention(net, mean_f, hp, across)
    cl = net.comb(torch.cat([base, ctx, a_cut, a_across], 2))
    if afeat is not None:
        cl = cl.masked_fill(~allowed_shifts(f, cut, across, out, adj, afeat[..., 2].float()), -1e4)
    return ls, cl


def load_curve_net(path, map_location="cpu") -> CurveCombAppearance:
    """CurveCombAppearance (or the adduct / comb-v2 variant) from a trainer checkpoint, in eval
    mode; width/depth from the checkpoint's ``arch`` (older checkpoints: d 128, 4 layers)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    arch = dict(ck.get("arch", {}))
    if arch.pop("comb2", False):
        cls = CurveCombV2Appearance
    else:
        cls = CurveCombAdductAppearance if arch.pop("adducts", False) else CurveCombAppearance
    net = cls(**arch)
    net.load_state_dict(remap_carrier_keys(ck["state"]))
    return net.eval()


def remap_carrier_keys(state: dict) -> dict:
    """Checkpoints from before the carrier head's dropout layer: carrier.0 / .2 -> .1 / .3."""
    if "carrier.0.weight" not in state:
        return state
    return {
        k.replace("carrier.2.", "carrier.3.").replace("carrier.0.", "carrier.1."): v
        for k, v in state.items()
    }

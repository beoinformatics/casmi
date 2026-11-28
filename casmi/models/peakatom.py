"""Peak-to-fragment cross-attention: which piece of this candidate explains this peak?
(design: meta/plan_peakatom.md, 2026-11-20)

A cross-encoder on top of the merged two-tower model. Per (molecule's spectra, candidate):
the merged encoder's peak states attend to the candidate's single-cleavage fragments (atom
states from a GIN over the heavy-atom graph, pooled per fragment), with an attention bias from
explicit mass matches between each peak and each fragment ion (7 hydrogen-shift channels).
The pair score is scale * cos(two-tower) + s_cross; s_cross starts at zero (zero-initialised
head), so a warm-started model starts as the merged model.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch import nn
from torch.nn import functional as F

from casmi.formula import M_H, M_PROTON
from casmi.fragment import FragmentConfig, enumerate_fragments
from casmi.models.encoders import Fourier
from casmi.models.merged import MergedConfig, MergedModel
from casmi.models.propensity import N_ATOM_FEAT, N_BOND_TYPES, GINLayer, mol_graph

RDLogger.DisableLog("rdApp.*")
# ion m/z = m_f +/- m_proton + k m_H with m_f the fragment's mass with the hydrogens its atoms had
# in the intact molecule. k = -1: the cut piece itself carries the charge (heterolytic cleavage,
# e.g. benzoyl C7H5O+ 105.034); k = 0: it gained one H (loss of a small neutral molecule, e.g.
# protonated benzoic acid 123.044 after ethylene loss); |k| >= 2: further rearrangements
H_SHIFTS = np.arange(-3, 4)
N_PHI = len(H_SHIFTS)


@dataclass(frozen=True)
class PeakAtomConfig:
    gnn_layers: int = 4
    cross_layers: int = 2
    n_heads: int = 8
    dropout: float = 0.1
    max_frags: int = 128  # incl. the intact molecule
    tol_ppm: float = 10.0
    tol_da: float = 0.003
    n_sample: int = 23  # window negatives with graphs per example (training)
    n_cross: int = 15  # of those, the top-n by two-tower score enter the cross loss
    rerank_top: int = 1024  # inference: candidates rescored per query (windows ~70 on average)
    # True: the peak-fragment score alone ranks the candidates in training (the two-tower model
    # only chooses which negatives); False: it is a correction added to the two-tower score
    standalone: bool = True
    # peak-to-peak self-attention after each cross layer: peaks coordinate their explanations
    # (complementary halves of one cleavage, competing claims on one fragment)
    peak_self: bool = False
    # > 0: Sinkhorn rounds per cross layer instead of one softmax: each peak distributes 1 unit
    # of assignment, each fragment absorbs at most frag_cap units, "unexplained" is unlimited
    sinkhorn_iters: int = 0
    frag_cap: float = 2.0
    # learned capacity: per layer, fragment and head, cap = 0.5 + softplus(linear(fragment state)),
    # initialised at ~frag_cap_init units; smooth cap so it always gets a gradient
    learn_cap: bool = False
    frag_cap_init: float = 3.0
    # fragments first ask the peaks "is my ion there?" (reverse cross-attention per layer); the
    # score also reads the fragment states (expected-but-missing evidence)
    reverse: bool = False
    # D2 (user, 2026-11-20): the score is the training-free physics cosine (casmi/physics.py,
    # depth-1 fragments) computed inside the model on the mass-match tensor phi, with a learned
    # per-fragment correction w_f -> w_f exp(g_f), g from the fragment state (zero-initialised:
    # step 0 is the physics model). Bond barriers / plateaus per edge come with the molecule batch
    # (edge_params, bond table casmi.bondtable.BarrierTable); log A per kind [bridge, ring].
    d2: bool = False
    d2_scale_init: float = 10.0
    d2_log_a: tuple[float, float] = (0.5, -0.5)
    # fragments kept up to max_frags: False = enumeration order, True = most probable first
    # (select_fragments; bond_barriers.* next to the checkpoint)
    frag_select: bool = False
    # the kept fragments' physics log-weight (select_fragments) as a fragment input, so the model
    # sees which fragments are likely, not only which survive the cap (needs frag_select)
    frag_logw: bool = False
    # Dcut (user, 2026-11-23): a fragment is a cleavage event, not only a piece. Besides the mean
    # over its atoms, pool the atoms at the cut (inside, on a broken bond), the atoms just across
    # the cut (outside, bonded to the fragment) and the rest of the molecule (the neutral loss);
    # zero-initialised projection, so step 0 equals the model without it
    cut_pools: bool = False
    # cleavage depth of the fragment set (user, 2026-11-24): 45 % of the intensity of the top-3
    # peaks is explained by depth-2 pieces only; with depth 2, use frag_select and ~512 slots
    frag_depth: int = 1
    # attention over the atoms at the cut (cut_in) and across it (cut_out), queried by the
    # fragment's mean state, added to the fragment state through a zero-initialised projection
    # (user, 2026-11-24; the same idea as Learned Physics int_att)
    frag_att: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ---- molecule tensors (numpy; data workers and inference) -------------------------------------
_FCFG = {1: FragmentConfig(max_depth=1), 2: FragmentConfig(max_depth=2)}


_BAR: dict = {}


def barrier_table(path: str):
    """BarrierTable by path prefix (``.../bond_barriers``), loaded once per process."""
    if path not in _BAR:
        from casmi.bondtable import BarrierTable

        _BAR[path] = BarrierTable(path)
    return _BAR[path]


def select_fragments(m, fr, bar, max_frags: int, with_logw: bool = False):
    """Indices of the fragments to keep: the intact molecule, then the ion-sized (m + H+ >= 50)
    cleavage fragments by physics weight, the product of the barrier table's p_b over the
    fragment's boundary bonds at the default energy (ring bonds sqrt(p), as in D2). Replaces
    truncation in enumeration (bond-index) order, which kept the fragments of one end of the
    SMILES for large molecules (user, 2026-11-21). ``with_logw`` also returns the kept
    fragments' log-weights (0 for the intact molecule)."""
    bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in m.GetBonds()], np.int64)
    if not len(bonds):
        idx = np.arange(min(len(fr.masses), max_frags))
        return (idx, np.zeros(len(idx), np.float32)) if with_logw else idx
    lp = np.log(np.clip(bar.bond_p(m, X_DEFAULT), 1e-4, 1 - 1e-4))
    mem = np.zeros((len(fr.masses), m.GetNumAtoms()), bool)
    for i, a in enumerate(fr.atoms):
        mem[i, list(a)] = True
    logw = (mem[:, bonds[:, 0]] ^ mem[:, bonds[:, 1]]).astype(np.float64) @ lp
    ok = np.asarray(fr.masses) + M_PROTON >= 50.0
    ok[0] = False
    rest = np.flatnonzero(ok)
    rest = rest[np.argsort(-logw[rest], kind="stable")]
    idx = np.concatenate([[0], rest])[:max_frags].astype(np.int64)
    if with_logw:
        lw = logw[idx].astype(np.float32)
        lw[0] = 0.0
        return idx, lw
    return idx


_MT_CACHE: OrderedDict = OrderedDict()  # shared across models (ensembles score the same rows)
_MT_SEL_KEY: dict = {}


def mol_tensors_cached(smiles: str, max_frags: int = 128, select: str | None = None, depth: int = 1,
                       size: int = 2048):  # fmt: skip
    """mol_tensors with a small LRU shared by all models in the process. The selection table is
    keyed by its file content, so models with identical barrier tables share entries (27 Nov:
    Dcut-family ensemble, four depth-2 members with the same table). Entries are read-only."""
    if select is not None and select not in _MT_SEL_KEY:
        import hashlib
        from pathlib import Path

        f = Path(str(select) + ".parquet")
        _MT_SEL_KEY[select] = hashlib.md5(f.read_bytes()).hexdigest() if f.exists() else select
    key = (smiles, max_frags, _MT_SEL_KEY.get(select), depth)
    if key in _MT_CACHE:
        _MT_CACHE.move_to_end(key)
        return _MT_CACHE[key]
    m = mol_tensors(smiles, max_frags, select, depth)
    _MT_CACHE[key] = m
    while len(_MT_CACHE) > size:
        _MT_CACHE.popitem(last=False)
    return m


def mol_tensors(smiles: str, max_frags: int = 128, select: str | None = None, depth: int = 1):
    """Heavy-atom graph + single-cleavage fragments, or None (unparsable / > 80 heavy atoms).
    Returns dict: x (n, N_ATOM_FEAT) float32, edges (E, 3) int16 [u, v, bond type],
    mem (F, n) bool fragment membership, mass (F,) float64 neutral (own H), depth (F,) int8.
    ``select``: None keeps the first ``max_frags`` in enumeration order (models up to D2 run 4);
    a bond-barrier path prefix keeps the intact molecule + the most probable fragments
    (select_fragments)."""
    g = mol_graph(smiles)
    m = Chem.MolFromSmiles(smiles) if g is not None else None
    fr = enumerate_fragments(m, _FCFG[depth]) if m is not None else None
    if fr is None:
        return None
    x, adj = g
    t, u, v = np.nonzero(adj)
    keep = u < v
    edges = np.stack([u[keep], v[keep], t[keep]], 1).astype(np.int16)
    logw = None
    if select:
        idx, logw = select_fragments(m, fr, barrier_table(select), max_frags, with_logw=True)
    else:
        idx = np.arange(min(len(fr.masses), max_frags))  # intact first, then cleavages
    mem = np.zeros((len(idx), x.shape[0]), bool)
    for i, j in enumerate(idx):
        mem[i, list(fr.atoms[j])] = True
    out = {
        "x": x,
        "edges": edges,
        "mem": mem,
        "mass": np.asarray(fr.masses)[idx].astype(np.float64),
        "depth": np.asarray(fr.depth)[idx].astype(np.int8),
    }
    if logw is not None:
        out["logw"] = logw
    return out


class MolCache:
    """LRU cache of mol_tensors by key (DB row)."""

    def __init__(self, smiles_of, size: int = 200_000, max_frags: int = 128, select=None, depth=1):
        self.smiles_of, self.size, self.max_frags, self.select = smiles_of, size, max_frags, select
        self.depth = depth
        self.d: OrderedDict = OrderedDict()

    def get(self, key: int):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = mol_tensors(self.smiles_of(key), self.max_frags, self.select, self.depth)
        self.d[key] = v
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return v


M_N2 = 28.0061
X_DEFAULT = 12.8  # energy per mode (meV) when the CE is unknown
D2_H_PRIOR = np.array([0.02, 0.08, 0.35, 0.35, 0.12, 0.06, 0.02])  # over H_SHIFTS (casmi.physics)


def edge_params(smiles: str, edges: np.ndarray, bar) -> dict | None:
    """Per-edge barrier E, plateau s, ring flag (aligned to mol_tensors edges [u, v, type]) and
    the molecule's atom count incl. H, from a casmi.bondtable.BarrierTable."""
    from casmi.bondtable import bond_keys

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    keys = bond_keys(m)
    by = {}
    for b, k in zip(m.GetBonds(), keys, strict=True):
        kind = "ring" if b.IsInRing() else "bridge"
        e, sp = bar.params(kind, k)
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        by[(min(u, v), max(u, v))] = (e, sp, b.IsInRing())
    out = np.array(
        [by.get((int(min(u, v)), int(max(u, v))), (40.0, 0.2, False)) for u, v, _ in edges]
    )
    n_all = m.GetNumAtoms() + sum(a.GetTotalNumHs() for a in m.GetAtoms())
    return {
        "bE": out[:, 0].astype(np.float32) if len(out) else np.zeros(0, np.float32),
        "bs": out[:, 1].astype(np.float32) if len(out) else np.zeros(0, np.float32),
        "bring": out[:, 2].astype(bool) if len(out) else np.zeros(0, bool),
        "nall": n_all,
    }


def collate_mols(mols: list, d2: bool | None = None) -> dict:
    """List of mol_tensors (None allowed) -> padded numpy batch: x (M, N, A), edges as
    (M, E, 3) with -1 padding, mem (M, F, N), mass (M, F), depth (M, F), fmask (M, F),
    amask (M, N), valid (M,). ``d2`` forces the D2 edge fields (needed when every molecule of
    a batch is None); by default they are present when any molecule carries them."""
    ok = [m for m in mols if m is not None]
    n = max([m["x"].shape[0] for m in ok], default=1)
    f = max([m["mem"].shape[0] for m in ok], default=1)
    e = max([len(m["edges"]) for m in ok], default=1)
    mm = len(mols)
    out = {
        "x": np.zeros((mm, n, N_ATOM_FEAT), np.float32),
        "edges": np.full((mm, max(e, 1), 3), -1, np.int16),
        "mem": np.zeros((mm, f, n), bool),
        "mass": np.zeros((mm, f), np.float64),
        "depth": np.zeros((mm, f), np.int8),
        "fmask": np.zeros((mm, f), bool),
        "amask": np.zeros((mm, n), bool),
        "valid": np.zeros(mm, bool),
        "logw": np.zeros((mm, f), np.float32),  # 0 when the molecule has none (no selection)
    }
    if d2 is None:
        d2 = any(m is not None and "bE" in m for m in mols)
    if d2:
        ee = max(e, 1)
        out.update(
            {
                "bE": np.full((mm, ee), 40.0, np.float32),
                "bs": np.zeros((mm, ee), np.float32),
                "bring": np.zeros((mm, ee), bool),
                "nall": np.ones(mm, np.float32),
            }
        )
    for i, m in enumerate(mols):
        if m is None:
            continue
        a, k = m["x"].shape[0], m["mem"].shape[0]
        out["x"][i, :a] = m["x"]
        out["edges"][i, : len(m["edges"])] = m["edges"]
        out["mem"][i, :k, :a] = m["mem"]
        out["mass"][i, :k] = m["mass"]
        out["depth"][i, :k] = m["depth"]
        out["fmask"][i, :k] = True
        out["amask"][i, :a] = True
        out["valid"][i] = True
        if "logw" in m:
            out["logw"][i, :k] = m["logw"]
        if d2 and "bE" in m:
            ne = len(m["bE"])
            out["bE"][i, :ne], out["bs"][i, :ne], out["bring"][i, :ne] = (
                m["bE"],
                m["bs"],
                m["bring"],
            )
            out["nall"][i] = m["nall"]
    return out


def dense_adj(edges: torch.Tensor, n: int) -> torch.Tensor:
    """(M, E, 3) edge lists (-1 padded) -> (M, T, n, n) float adjacency."""
    m = edges.shape[0]
    adj = torch.zeros(m, N_BOND_TYPES, n, n, device=edges.device)
    e = edges.long()
    ok = e[..., 0] >= 0
    bi = torch.arange(m, device=edges.device)[:, None].expand_as(e[..., 0])[ok]
    u, v, t = e[..., 0][ok], e[..., 1][ok], e[..., 2][ok]
    adj[bi, t, u, v] = 1.0
    adj[bi, t, v, u] = 1.0
    return adj


# ---- model ------------------------------------------------------------------------------------
class CrossLayer(nn.Module):
    """Peaks (queries) attend to fragments + an 'unexplained' token; attention bias and a value
    term from the peak-fragment mass-match channels."""

    def __init__(
        self,
        d: int,
        n_heads: int,
        dropout: float,
        sinkhorn_iters: int = 0,
        cap: float = 2.0,
        learn_cap: bool = False,
        cap_init: float = 4.0,
    ):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.iters, self.log_cap = sinkhorn_iters, math.log(cap)
        self.cap_head = None
        if learn_cap:  # capacity per fragment and head from the fragment state
            self.cap_head = nn.Linear(d, n_heads)
            nn.init.zeros_(self.cap_head.weight)
            nn.init.constant_(self.cap_head.bias, math.log(math.expm1(cap_init - 0.5)))
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.null_k = nn.Parameter(torch.zeros(1, 1, d))
        self.null_v = nn.Parameter(torch.zeros(1, 1, d))
        self.bias = nn.Linear(N_PHI, n_heads, bias=False)
        nn.init.constant_(self.bias.weight, 2.0)  # start: attend to mass-matching fragments
        self.phi_v = nn.Linear(n_heads * N_PHI, d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d, d),
        )
        self.drop = nn.Dropout(dropout)

    def capacity(self, f):
        """(M, F, d) fragment states -> log capacity (M, H, 1, 1 + F); column 0 (unexplained)
        is unlimited (its entry is unused)."""
        lc = torch.log(0.5 + F.softplus(self.cap_head(f.float())))  # (M, F, H)
        lc = lc.permute(0, 2, 1).unsqueeze(2)
        return F.pad(lc, (1, 0), value=0.0)

    def assign(self, logits, pmask, log_cap=None):
        """Logits (M, H, P, 1 + F) (column 0 = unexplained) -> assignment weights, rows sum to 1.
        Sinkhorn mode: alternate row normalisation with capping each fragment column at
        ``cap`` units summed over the real peaks (log domain); excess moves to other options."""
        if not self.iters:
            return logits.softmax(-1)
        lg = logits.log_softmax(-1)
        real = pmask[:, None, :, None]
        cap = self.log_cap if log_cap is None else log_cap
        for _ in range(self.iters):
            col = lg.masked_fill(~real, -1e4).logsumexp(-2, keepdim=True)  # (M, H, 1, 1 + F)
            if log_cap is None:  # fixed cap (run C): hard clip
                excess = (col - cap).clamp(min=0)
            else:  # learned cap: smooth (softplus, beta 4) so the cap always gets a gradient
                excess = F.softplus(4.0 * (col - cap)) / 4.0
            excess = torch.cat([torch.zeros_like(excess[..., :1]), excess[..., 1:]], -1)
            lg = (lg - excess).log_softmax(-1)
        return lg.exp()

    def forward(self, p, f, fmask, phi, pmask=None):
        """p (M, P, d) peaks, f (M, F, d) fragments, fmask (M, F), phi (M, P, F, N_PHI),
        pmask (M, P) real peaks (needed in Sinkhorn mode)."""
        m, np_, d = p.shape
        fk = torch.cat([self.null_k.expand(m, -1, -1), self.nk(f)], 1)
        fv = torch.cat([self.null_v.expand(m, -1, -1), self.nk(f)], 1)
        q = self.q(self.nq(p)).view(m, np_, self.h, self.dh).transpose(1, 2)
        k = self.k(fk).view(m, -1, self.h, self.dh).transpose(1, 2)
        v = self.v(fv).view(m, -1, self.h, self.dh).transpose(1, 2)
        phi0 = F.pad(phi, (0, 0, 1, 0))  # null token: no mass match
        bias = self.bias(phi0).permute(0, 3, 1, 2)  # (M, H, P, 1 + F)
        km = F.pad(fmask, (1, 0), value=True)
        with torch.autocast(p.device.type, enabled=False):
            a = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.dh) + bias.float()
            lcap = self.capacity(self.nk(f)) if self.cap_head is not None else None
            a = self.assign(a.masked_fill(~km[:, None, None, :], -1e4), pmask, lcap)
            self.last_unexpl = a[..., 0].mean(1)  # (M, P): share assigned to 'unexplained'
            a = self.drop(a)
            o = (a @ v.float()).transpose(1, 2).reshape(m, np_, d)
            ph = torch.einsum("mhpf,mpfc->mphc", a, phi0.float()).reshape(m, np_, -1)
        o = self.o(o.to(p.dtype)) + self.phi_v(ph.to(p.dtype))
        p = p + self.drop(o)
        return p + self.drop(self.ff(p))


class ReverseLayer(nn.Module):
    """Fragments (queries) attend to the peaks + an 'absent' token, with the transposed mass-match
    bias: each fragment learns whether its ion is in the spectrum."""

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.null_k = nn.Parameter(torch.zeros(1, 1, d))
        self.null_v = nn.Parameter(torch.zeros(1, 1, d))
        self.bias = nn.Linear(N_PHI, n_heads, bias=False)
        nn.init.constant_(self.bias.weight, 2.0)
        self.phi_v = nn.Linear(n_heads * N_PHI, d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, f, p, pmask, phi):
        """f (M, F, d) fragments, p (M, P, d) peaks, pmask (M, P), phi (M, P, F, N_PHI)."""
        m, nf, d = f.shape
        pk = torch.cat([self.null_k.expand(m, -1, -1), self.nk(p)], 1)
        pv = torch.cat([self.null_v.expand(m, -1, -1), self.nk(p)], 1)
        q = self.q(self.nq(f)).view(m, nf, self.h, self.dh).transpose(1, 2)
        k = self.k(pk).view(m, -1, self.h, self.dh).transpose(1, 2)
        v = self.v(pv).view(m, -1, self.h, self.dh).transpose(1, 2)
        phit = F.pad(phi.transpose(1, 2), (0, 0, 1, 0))  # (M, F, 1 + P, N_PHI); null: no match
        bias = self.bias(phit).permute(0, 3, 1, 2)  # (M, H, F, 1 + P)
        km = F.pad(pmask, (1, 0), value=True)
        with torch.autocast(f.device.type, enabled=False):
            a = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.dh) + bias.float()
            a = a.masked_fill(~km[:, None, None, :], -1e4).softmax(-1)
            a = self.drop(a)
            o = (a @ v.float()).transpose(1, 2).reshape(m, nf, d)
            ph = torch.einsum("mhfp,mfpc->mfhc", a, phit.float()).reshape(m, nf, -1)
        o = self.o(o.to(f.dtype)) + self.phi_v(ph.to(f.dtype))
        f = f + self.drop(o)
        return f + self.drop(self.ff(f))


class PeakAtomModel(nn.Module):
    def __init__(self, mcfg: MergedConfig, cfg: PeakAtomConfig = PeakAtomConfig()):
        super().__init__()
        self.cfg, self.mcfg = cfg, mcfg
        self.base = MergedModel(mcfg)  # two-tower: peak states, CLS, cosine score
        d = mcfg.d_model
        self.atom_in = nn.Linear(N_ATOM_FEAT, d)
        self.gnn = nn.ModuleList(GINLayer(d, cfg.dropout) for _ in range(cfg.gnn_layers))
        self.depth = nn.Embedding(3, d)
        self.fmass = Fourier(16, 0.01, 1000.0)
        self.fmass_in = nn.Linear(32, d)
        if cfg.frag_logw:
            self.flogw = nn.Linear(2, d)
            nn.init.zeros_(self.flogw.weight)
            nn.init.zeros_(self.flogw.bias)
        if cfg.cut_pools:
            self.fcut = nn.Linear(3 * d, d)
            nn.init.zeros_(self.fcut.weight)
            nn.init.zeros_(self.fcut.bias)
        if cfg.frag_att:
            self.fatt_q, self.fatt_k, self.fatt_v = (nn.Linear(d, d, bias=False) for _ in range(3))
            self.fatt = nn.Linear(2 * d, d)
            nn.init.zeros_(self.fatt.weight)
            nn.init.zeros_(self.fatt.bias)
        self.cross = nn.ModuleList(
            CrossLayer(
                d,
                cfg.n_heads,
                cfg.dropout,
                cfg.sinkhorn_iters,
                cfg.frag_cap,
                cfg.learn_cap,
                cfg.frag_cap_init,
            )
            for _ in range(cfg.cross_layers)
        )
        if cfg.reverse:
            self.rev = nn.ModuleList(
                ReverseLayer(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.cross_layers)
            )
            self.fnorm = nn.LayerNorm(d)
        if cfg.peak_self:
            self.peak_self = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    d,
                    cfg.n_heads,
                    4 * d,
                    cfg.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.cross_layers)
            )
        self.norm = nn.LayerNorm(d)
        n_in = 3 * d if cfg.reverse else 2 * d  # + pooled fragment states
        self.head = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, 1))
        if cfg.d2:
            self.g_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            nn.init.zeros_(self.g_head[1].weight)
            nn.init.zeros_(self.g_head[1].bias)
            self.d2_log_scale = nn.Parameter(torch.tensor(math.log(cfg.d2_scale_init)))
            self.register_buffer("d2_log_a", torch.tensor(list(cfg.d2_log_a), dtype=torch.float32))
            self.register_buffer(
                "d2_h", torch.tensor(D2_H_PRIOR / D2_H_PRIOR.sum(), dtype=torch.float32)
            )
        if not cfg.standalone:  # a correction: start as the two-tower model
            nn.init.zeros_(self.head[2].weight)
            nn.init.zeros_(self.head[2].bias)

    # two-tower pieces (ranker interface delegates to the base model)
    @property
    def mol(self):
        return self.base.mol

    def scale(self):
        return self.base.scale()

    def fragments(self, mb: dict) -> torch.Tensor:
        """Molecule batch (torch) -> fragment states (M, F, d)."""
        x, amask = mb["x"], mb["amask"]
        adj = dense_adj(mb["edges"], x.shape[1])
        h = self.atom_in(x)
        for layer in self.gnn:
            h = layer(h, adj) * amask.unsqueeze(-1)
        mem = mb["mem"].float()
        fs = (mem @ h.float()) / mem.sum(-1, keepdim=True).clamp(min=1)
        if self.cfg.cut_pools:
            fs = fs + self.fcut(self.cut_pools(mem, adj, amask, h.float()))
        if self.cfg.frag_att:
            fs = fs + self.fatt(self.cut_attention(fs, mem, adj, amask, h.float()))
        fs = fs.to(h.dtype) + self.depth(mb["depth"].long().clamp(0, 2))
        fs = fs + self.fmass_in(self.fmass(mb["mass"].float()))
        if self.cfg.frag_logw:
            lw = mb["logw"].float().clamp(-30.0, 0.0)[..., None]
            fs = fs + self.flogw(torch.cat([lw / 10.0, torch.exp(lw)], -1)).to(fs.dtype)
        return fs

    @staticmethod
    def cut_masks(mem, adj, amask):
        """Role masks per fragment, each (M, F, N) float: cut_in = fragment atoms with a bond to
        an outside atom, cut_out = outside atoms bonded to the fragment, rest = all outside atoms.
        Empty for the intact molecule. ``adj`` (M, T, N, N) from dense_adj."""
        a = adj.sum(1).clamp(max=1.0)  # any bond type, (M, N, N), symmetric
        out = (1.0 - mem) * amask[:, None, :].float()
        cut_in = mem * ((out @ a) > 0).float()
        cut_out = out * ((mem @ a) > 0).float()
        return cut_in, cut_out, out

    def cut_attention(self, fs, mem, adj, amask, h):
        """Attention pooling of atom states over cut_in and cut_out, queried by the fragment
        state: (M, F, 2 d); fragments without such atoms (the intact molecule) get zeros."""
        cut_in, cut_out, _ = self.cut_masks(mem, adj, amask)
        q, k, v = self.fatt_q(fs), self.fatt_k(h), self.fatt_v(h)
        sc = torch.einsum("mfd,mnd->mfn", q, k) / math.sqrt(k.shape[-1])
        outs = []
        for r in (cut_in, cut_out):
            a = torch.softmax(sc.masked_fill(r <= 0, -1e4), -1) * (r > 0)
            a = a / a.sum(-1, keepdim=True).clamp(min=1e-9)
            outs.append(torch.einsum("mfn,mnd->mfd", a, v))
        return torch.cat(outs, -1)

    def cut_pools(self, mem, adj, amask, h):
        """Mean atom state over each role mask, concatenated: (M, F, 3 d)."""
        roles = self.cut_masks(mem, adj, amask)
        pools = [(r @ h) / r.sum(-1, keepdim=True).clamp(min=1) for r in roles]
        return torch.cat(pools, -1)

    def phi(self, mz, pol, mass, pmask, fmask):
        """Mass-match channels (M, P, F, N_PHI): peak m/z vs fragment ion m/z + k H."""
        cfg = self.cfg
        sign = 1.0 - 2.0 * pol  # +1 positive, -1 negative
        # float32 is enough: ~1e-4 Da resolution at m/z 1200 vs a >= 3 mDa tolerance
        ion = mass[:, None, :].float() + (sign * M_PROTON)[..., None].float()  # (M, P, F)
        shifts = torch.as_tensor(H_SHIFTS * M_H, device=mz.device, dtype=torch.float32)
        delta = mz[..., None, None].float() - ion[..., None] - shifts  # (M, P, F, N_PHI)
        tol = (mz.float() * cfg.tol_ppm * 1e-6).clamp(min=cfg.tol_da)
        out = torch.exp(-0.5 * (delta / tol[..., None, None]) ** 2)
        return out * (pmask[:, :, None, None] & fmask[:, None, :, None]).float()

    def d2_score(self, f, phi, peak_mz, peak_w, peak_ce, pmask, mb) -> torch.Tensor:
        """Physics cosine with learned fragment corrections (see PeakAtomConfig.d2) -> (M,).
        Always fp32: under fp16 autocast the einsum and the sqrt of near-zero predicted heights
        overflow, and the GradScaler then skips every step (first D2 pod run, 2026-11-20)."""
        with torch.autocast(device_type=phi.device.type, enabled=False):
            return self._d2_score(
                f.float(), phi.float(), peak_mz.float(), peak_w.float(), peak_ce, pmask, mb
            )

    def _d2_score(self, f, phi, peak_mz, peak_w, peak_ce, pmask, mb) -> torch.Tensor:
        e = mb["edges"].long()
        eok = (e[..., 0] >= 0).float()
        u, v = e[..., 0].clamp(min=0), e[..., 1].clamp(min=0)
        mem = mb["mem"].float()  # (M, F, N)
        nf = mem.shape[1]
        mu = mem.gather(2, u[:, None, :].expand(-1, nf, -1))
        mv = mem.gather(2, v[:, None, :].expand(-1, nf, -1))
        bound = (mu - mv).abs() * eok[:, None, :]  # (M, F, E): exactly one end inside
        m0 = mb["mass"][:, 0].float()  # intact molecule (neutral)
        ce = peak_ce.float() * 100.0
        known = (ce > 0) & pmask
        ce_q = (ce * known).sum(-1) / known.sum(-1).clamp(min=1)
        x = ce_q * M_N2 / (M_N2 + m0) / (3 * mb["nall"].float() - 6).clamp(min=1) * 1000.0
        x = torch.where(known.any(-1), x, torch.full_like(x, X_DEFAULT)).clamp(min=0.5)
        ring = mb["bring"]
        la = torch.where(ring, self.d2_log_a[1], self.d2_log_a[0])
        q = mb["bs"].float() * (1 - torch.exp(-torch.exp(la - mb["bE"].float() / x[:, None])))
        p = torch.where(ring, q.clamp(min=1e-8).sqrt(), q).clamp(1e-4, 1 - 1e-4)
        logw = torch.einsum("mfe,me->mf", bound, p.log())
        fm = mb["fmask"] & (mb["depth"] > 0)
        mass = mb["mass"].float()
        fm = fm & (mass + M_PROTON >= 50.0) & (mass < m0[:, None])
        g = self.g_head(f).squeeze(-1).float()
        w = torch.exp(logw + g) * fm.float()  # (M, F)
        # a fragment ion's unit is shared by the peaks it matches (two peaks within tolerance of
        # one ion would each take it in full: cos 1.046 > 1 in the third pod run, 2026-11-21)
        phi = phi.float()
        phi = phi / phi.sum(1, keepdim=True).clamp(min=1.0)
        pred = torch.einsum("mpfk,mf,k->mp", phi, w, self.d2_h)
        pv = (pmask & (peak_mz >= 50.0) & (peak_mz < m0[:, None])).float()
        obs = peak_w.float() * pv
        # the sqrt floor enters the predicted norm too (sum_p (pred_p + eps) <= sum_f w_f + eps P),
        # so cos <= 1; without it the second pod run drove all w -> 0 for cos ~ 1e3 (2026-11-20)
        eps = 1e-6
        cos = (obs * (pred + eps).sqrt()).sum(-1) / (
            obs.norm(dim=-1) * (w.sum(-1) + eps * pv.sum(-1)).clamp(min=1e-12).sqrt() + 1e-9
        )
        self.last_cos, self.last_pred = cos, pred
        return self.d2_log_scale.exp() * cos

    def cross_score(
        self, tok, pmask, cls, peak_mz, peak_pol, peak_w, mb, peak_ce=None
    ) -> torch.Tensor:
        """tok (M, P, d) peak states, cls (M, d), peak_* (M, P), mb molecule batch -> (M,)."""
        f = self.fragments(mb)
        fmask = mb["fmask"]
        ab = getattr(self, "ablate", "")  # diagnostics: what does the score rely on?
        if ab == "only_whole":  # the intact molecule (fragment 0) alone
            fmask = fmask & (torch.arange(fmask.shape[1], device=fmask.device) == 0)
        elif ab == "no_whole":
            fmask = fmask & (torch.arange(fmask.shape[1], device=fmask.device) > 0)
        mb = {**mb, "fmask": fmask}
        phi = self.phi(peak_mz, peak_pol, mb["mass"], pmask, fmask)
        if ab == "phi_zero":  # no mass matches: fragments by structure only
            phi = torch.zeros_like(phi)
        self.last_match = phi.amax((2, 3)) > 0.5  # (M, P): an ion of some fragment matches
        p = tok
        for i, layer in enumerate(self.cross):
            if self.cfg.reverse:
                f = self.rev[i](f, p, pmask, phi)
            p = layer(p, f, fmask, phi, pmask)
            if self.cfg.peak_self:
                p = self.peak_self[i](p, src_key_padding_mask=~pmask)
        if self.cfg.d2:
            if peak_ce is None:
                peak_ce = torch.full_like(peak_mz, -0.01)
            s = self.d2_score(f, phi, peak_mz, peak_w, peak_ce, pmask, mb)
            return s * mb["valid"].float()
        w = peak_w * pmask.float()
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
        pooled = (self.norm(p) * w.unsqueeze(-1)).sum(1)
        parts = [pooled, cls]
        if self.cfg.reverse:  # mean fragment state: did the candidate's expected ions show up?
            fm = fmask.float().unsqueeze(-1)
            parts.append((self.fnorm(f) * fm).sum(1) / fm.sum(1).clamp(min=1))
        s = self.head(torch.cat(parts, -1)).squeeze(-1)
        return s * mb["valid"].float()

    def encode_spectra(self, b: dict):
        """Merged batch -> (emb, z, peak states (B, P, d), CLS state (B, d))."""
        emb, z = self.base.heads_batch(b)
        x = self.base.enc.last_tokens
        return emb, z, x[:, 1:], x[:, 0]

    # ---- ranker interface (casmi/candidates/learned.py) ----------------------------------------
    def score_cols(self, bits):
        return self.base.score_cols(bits)

    @torch.no_grad()
    def spec(self, *a):
        """Two-tower query row (as MergedModel.spec); keeps the query's peak states for
        ``cross_rerank``."""
        e = self.base.spec(*a)
        tok, m = self.base.last_query
        x = self.base.enc.last_tokens
        dev = x.device
        self._q = {
            "tok": x[:, 1:],
            "cls": x[:, 0],
            "pmask": torch.as_tensor(m, device=dev)[None],
            "mz": torch.as_tensor(tok[:, 0], device=dev)[None],
            "pol": torch.as_tensor(tok[:, 8], device=dev)[None],
            "w": torch.as_tensor(tok[:, 1], device=dev)[None],
            "ce": torch.as_tensor(tok[:, 5], device=dev)[None],
        }
        return e

    def barrier_path(self) -> str:
        """bond_barriers path prefix next to the checkpoint (``self.d2_dir``, set by load_model;
        package_kaggle ships a model dir's .parquet/.json). No fallback to a local artifacts/
        path: on Kaggle it would not exist, elsewhere it could differ from the trained table."""
        d = getattr(self, "d2_dir", None)
        if d is None or not (Path(d) / "bond_barriers.parquet").exists():
            raise FileNotFoundError(f"bond_barriers.* not next to the checkpoint ({d})")
        return str(Path(d) / "bond_barriers")

    def d2_table(self):
        """BarrierTable for D2 edge parameters."""
        return barrier_table(self.barrier_path())

    @torch.no_grad()
    def cross_rerank(self, sim: np.ndarray, smiles, chunk: int = 64) -> np.ndarray:
        """Cosine scores of a window -> + s_cross / scale for the top ``rerank_top`` rows (the
        training objective's units: scale * cos + s_cross). The raw cross scores of those rows
        are kept in ``self.last_cross`` (NaN elsewhere) for diagnostics."""
        q = getattr(self, "_q", None)
        if q is None or not len(sim):
            return sim
        top = np.argsort(-sim, kind="stable")[: self.cfg.rerank_top]
        out = sim.astype(np.float64).copy()
        self.last_cross = np.full(len(sim), np.nan)
        scale = float(self.scale())
        dev = q["tok"].device
        for s0 in range(0, len(top), chunk):
            idx = top[s0 : s0 + chunk]
            sel = self.barrier_path() if self.cfg.frag_select else None
            mols = [
                mol_tensors_cached(smiles[i], self.cfg.max_frags, sel, self.cfg.frag_depth)
                for i in idx
            ]
            if self.cfg.d2:
                bar = self.d2_table()
                mols = [
                    None if m is None else {**m, **(edge_params(smiles[i], m["edges"], bar) or {})}
                    for m, i in zip(mols, idx, strict=True)
                ]
            mb = collate_mols(mols, d2=self.cfg.d2)
            mb = {k: torch.from_numpy(v).to(dev) for k, v in mb.items()}
            n = len(idx)
            rep = lambda t, n=n: t.expand(n, *t.shape[1:])  # noqa: E731
            sx = self.cross_score(
                rep(q["tok"]),
                rep(q["pmask"]),
                rep(q["cls"]),
                rep(q["mz"]),
                rep(q["pol"]),
                rep(q["w"]),
                mb,
                peak_ce=rep(q["ce"]) if "ce" in q else None,
            )
            sx = sx.float().cpu().numpy()
            self.last_cross[idx] = sx
            out[idx] += sx / scale
        return out

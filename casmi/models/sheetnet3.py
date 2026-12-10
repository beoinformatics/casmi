"""SheetNet v3 (8 Dec): molecule-aware pieces.

SheetNet2's spectrum side (difference-matrix transformer, defect-aware bins, quantiles, cell ->
peak cross-attention) with a molecule side that knows where each piece sits in the candidate:

  - a GIN over the candidate's heavy atoms (casmi.models.propensity.GINLayer), warm-started from
    the Dcut model's atom_in / gnn weights (same width 256),
  - piece embedding = composition embedding (counts incl. H + defect-aware mass bin)
    + linear(mean atom state over the piece's atoms)
    + linear(mean atom states at the cut: piece atoms bonded to the outside, outside atoms bonded
      to the piece) + depth embedding + linear(log w, w), log w = the piece's bond-barrier
    log-probability (casmi.sheets.sheet3),
  - cells are the candidate's own pieces (diagonal) and its one-cut containments (pairs); a
    candidate's score = temperature * mean logit over its own cells. Pieces are no longer shared
    across candidates by composition, so positional isomers get different embeddings.

Sheets: artifacts/sheets_v3 (scripts/build_sheets3.py).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from casmi.models.propensity import N_ATOM_FEAT, N_BOND_TYPES, GINLayer, mol_graph
from casmi.sheets import M_H_ATOM as M_H  # noqa: E402
from casmi.models.sheetnet2 import Ctx, SheetNet2, SheetNet2Config, _bin
from casmi.sheets import ELEMENTS


@dataclass
class SheetNet3Config(SheetNet2Config):
    gnn_layers: int = 4
    max_atoms: int = 80
    mol_dropout: float = 0.0  # rung 2b: dropout on the molecule-aware piece features (training only)

    def to_dict(self) -> dict:
        return asdict(self)


class SheetStore3:
    def __init__(self, path: str | None = "artifacts/sheets_v3"):
        self.extra: dict[int, dict] = {}
        self._graphs: OrderedDict = OrderedDict()
        if path is None or not Path(path, "meta.parquet").exists():  # on-the-fly only (Kaggle)
            self.counts = np.zeros((0, len(ELEMENTS) + 1), np.int16)
            self.mass = np.zeros(0, np.float32)
            self.ik14, self.smiles = np.array([], object), np.array([], object)
            self.index: dict[str, int] = {}
            self._names: dict[str, int] = {}
            return
        comp = pd.read_parquet(f"{path}/compositions.parquet")
        self._names = {str(n): i for i, n in enumerate(comp.name)}
        self.counts = np.ascontiguousarray(comp[[*ELEMENTS, "H"]].to_numpy(np.int16))
        self.mass = np.ascontiguousarray(comp.mass.to_numpy(np.float32))
        meta = pd.read_parquet(f"{path}/meta.parquet")
        self.ik14, self.smiles = meta.ik14.to_numpy(), meta.smiles.to_numpy()
        self.index = {str(k): i for i, k in enumerate(self.ik14)}
        ld = lambda n: np.load(f"{path}/{n}.npy", mmap_mode="r")  # noqa: E731
        self.p_off, self.r_off = np.load(f"{path}/p_off.npy"), np.load(f"{path}/r_off.npy")
        self.p_val, self.p_depth, self.p_logw = ld("p_val"), ld("p_depth"), ld("p_logw")
        self.p_atoms, self.r_val = ld("p_atoms"), ld("r_val")

    def __len__(self) -> int:
        return len(self.ik14)

    def add(self, key: str, smiles: str, sh) -> int:
        """Append a casmi.sheets.Sheet3 computed on the fly; returns its index."""
        ids = []
        new_c, new_m = [], []
        for n, c, h, m in zip(sh.pieces, sh.counts, sh.h, sh.mass, strict=True):
            j = self._names.get(n)
            if j is None:
                j = self._names[n] = len(self.mass) + len(new_m)
                new_c.append(np.append(np.asarray(c, np.int16), np.int16(h)))
                new_m.append(np.float32(m))
            ids.append(j)
        if new_m:
            self.counts = np.ascontiguousarray(np.vstack([self.counts, np.stack(new_c)]))
            self.mass = np.ascontiguousarray(np.append(self.mass, np.array(new_m, np.float32)))
        i = len(self.ik14) + len(self.extra)
        self.extra[i] = {"comp": np.asarray(ids, np.int64), "depth": np.asarray(sh.depth),
                         "logw": np.asarray(sh.logw, np.float32), "atoms": np.asarray(sh.atoms),
                         "pairs": np.asarray(sh.pairs).reshape(-1, 2), "smiles": smiles}  # fmt: skip
        self.index[key] = i
        return i

    def sheet(self, i: int) -> dict:
        if i >= len(self.ik14):
            return self.extra[i]
        a, b = self.p_off[i], self.p_off[i + 1]
        at = np.asarray(self.p_atoms[2 * a : 2 * b]).reshape(-1, 2)
        return {"comp": np.asarray(self.p_val[a:b]), "depth": np.asarray(self.p_depth[a:b]),
                "logw": np.asarray(self.p_logw[a:b], np.float32), "atoms": at,
                "pairs": np.asarray(self.r_val[self.r_off[i] : self.r_off[i + 1]]).reshape(-1, 2)}  # fmt: skip

    def graph(self, i: int):
        g = self._graphs.get(i)
        if g is None:
            g = mol_graph(str(self.extra[i]["smiles"] if i >= len(self.ik14) else self.smiles[i]))
            self._graphs[i] = g
            if len(self._graphs) > 50_000:
                self._graphs.popitem(last=False)
        return g


def _bits_to_mask(atoms: np.ndarray, n: int) -> np.ndarray:
    """(P, 2) uint64 -> (P, n) bool."""
    idx = np.arange(n)
    lo = (atoms[:, 0:1] >> np.minimum(idx, 63).astype(np.uint64)) & np.uint64(1)
    hi = (atoms[:, 1:2] >> np.maximum(idx - 64, 0).astype(np.uint64)) & np.uint64(1)
    return np.where(idx < 64, lo, hi).astype(bool)


def collate_groups(store: SheetStore3, groups: list[list[int]], max_pairs: int = 800):
    """Molecules of all groups (true first per group), padded: x (M, N, F), adj (M, T, N, N),
    amask (M, N); piece slots per molecule (M, P): comp, depth, logw, valid, mask (M, P, N);
    cells as flat arrays of slot indices into the (M * P) flattened slots: cell_p, cell_c
    (-1 for diagonal cells), cell_m (molecule); mol_group, group_sizes."""
    mols = [i for g in groups for i in g]
    graphs = [store.graph(i) for i in mols]
    sheets = [store.sheet(i) for i in mols]
    n = max((g[0].shape[0] for g in graphs if g is not None), default=1)
    P = max(len(sh["comp"]) for sh in sheets)
    M = len(mols)
    x = np.zeros((M, n, N_ATOM_FEAT), np.float32)
    adj = np.zeros((M, N_BOND_TYPES, n, n), np.float32)
    amask = np.zeros((M, n), bool)
    comp = np.zeros((M, P), np.int64)
    depth = np.zeros((M, P), np.int64)
    logw = np.zeros((M, P), np.float32)
    valid = np.zeros((M, P), bool)
    mask = np.zeros((M, P, n), bool)
    cp, cc, cm = [], [], []
    for m, (g, sh) in enumerate(zip(graphs, sheets, strict=True)):
        if g is not None:
            k = g[0].shape[0]
            x[m, :k], adj[m, :, :k, :k], amask[m, :k] = g[0], g[1], True
        p = len(sh["comp"])
        comp[m, :p], depth[m, :p], logw[m, :p], valid[m, :p] = (
            sh["comp"],
            sh["depth"],
            sh["logw"],
            True,
        )
        mask[m, :p] = _bits_to_mask(sh["atoms"], n)
        pr = sh["pairs"][:max_pairs].astype(np.int64)  # int16 in the table: offsets overflow
        base = m * P
        cp.append(np.concatenate([np.arange(p), pr[:, 0]]) + base)
        cc.append(np.concatenate([np.full(p, -1), pr[:, 1] + base]))
        cm.append(np.full(p + len(pr), m))
    mol_group = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    return {"x": x, "adj": adj, "amask": amask, "comp": comp, "depth": depth, "logw": logw,
            "valid": valid, "mask": mask, "cell_p": np.concatenate(cp),
            "cell_c": np.concatenate(cc), "cell_m": np.concatenate(cm),
            "mol_group": mol_group, "group_sizes": np.array([len(g) for g in groups])}  # fmt: skip


class SheetNet3(SheetNet2):
    def __init__(self, cfg: SheetNet3Config | None = None):
        cfg = cfg or SheetNet3Config()
        super().__init__(cfg)
        d = cfg.d
        self.atom_in = nn.Linear(N_ATOM_FEAT, d)
        self.gnn = nn.ModuleList(GINLayer(d, cfg.dropout) for _ in range(cfg.gnn_layers))
        self.pool_in = nn.Linear(d, d)
        self.cut_in = nn.Linear(2 * d, d)
        self.depth_emb = nn.Embedding(3, d)
        self.logw_in = nn.Linear(2, d)
        for lin in (self.pool_in, self.cut_in, self.logw_in):
            nn.init.zeros_(lin.bias)

    def warm_start_gnn(self, dcut_state: dict) -> int:
        """Copy Dcut's atom_in / gnn weights (same width); returns the number of tensors copied."""
        own = self.state_dict()
        n = 0
        for k, v in dcut_state.items():
            if k.startswith(("atom_in.", "gnn.")) and k in own and own[k].shape == v.shape:
                own[k] = v
                n += 1
        self.load_state_dict(own)
        return n

    def pieces(self, store: SheetStore3, cb: dict, device):
        """Piece embeddings and masses, flattened over (M * P) slots (invalid slots are padding)."""
        t = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)  # noqa: E731
        x, adj, amask = t(cb["x"]), t(cb["adj"]), t(cb["amask"])
        h = self.atom_in(x)
        for layer in self.gnn:
            h = layer(h, adj) * amask.unsqueeze(-1)
        mask = t(cb["mask"]).to(h.dtype)  # (M, P, N)
        a = adj.sum(1).clamp(max=1.0).to(h.dtype)  # (M, N, N) any bond
        pool = torch.bmm(mask, h) / mask.sum(-1, keepdim=True).clamp(min=1)
        outside = (1.0 - mask) * amask[:, None, :].to(h.dtype)
        cut_in = mask * (torch.bmm(outside, a) > 0).to(h.dtype)
        cut_out = outside * (torch.bmm(mask, a) > 0).to(h.dtype)
        ci = torch.bmm(cut_in, h) / cut_in.sum(-1, keepdim=True).clamp(min=1)
        co = torch.bmm(cut_out, h) / cut_out.sum(-1, keepdim=True).clamp(min=1)
        comp = t(cb["comp"], torch.long)
        counts = torch.as_tensor(store.counts, device=device)[comp]  # (M, P, 10)
        mass = torch.as_tensor(store.mass, device=device)[comp]  # (M, P)
        lw = t(cb["logw"]).float().clamp(-30.0, 0.0)[..., None]
        Mn, P = comp.shape
        mol = self.pool_in(pool) + self.cut_in(torch.cat([ci, co], -1))
        md = getattr(self.cfg, "mol_dropout", 0.0)
        if md > 0 and self.training:
            mol = nn.functional.dropout(mol, md)
        e = (self.piece(counts.reshape(Mn * P, -1), mass.reshape(-1)).reshape(Mn, P, -1) + mol
             + self.depth_emb(t(cb["depth"], torch.long).clamp(0, 2))
             + self.logw_in(torch.cat([lw / 10.0, torch.exp(lw)], -1)))  # fmt: skip
        return e.reshape(Mn * P, -1), mass.reshape(-1)


def rival_idf(net, ctx: Ctx, mass_mp: torch.Tensor, valid: torch.Tensor, mol_group, n_groups: int,
              chunk: int = 64) -> torch.Tensor:
    """(B, N): 1 - share of the group's candidates whose pieces +- kH (comb_k, comb_ppm) explain
    each fragment peak. Shared evidence -> 0, evidence only this candidate has -> near 1."""
    device = ctx.tmass.device
    mg = torch.as_tensor(mol_group, device=device, dtype=torch.long)
    ks = torch.tensor(net.cfg.comb_k, device=device, dtype=torch.float32) * M_H
    n = ctx.tmass.shape[1]
    matched = torch.zeros(len(mg), n, dtype=torch.bool, device=device)
    with torch.no_grad():
        for s in range(0, len(mg), chunk):
            g = mg[s : s + chunk]
            tm = ctx.tmass[g].float()  # (c, N)
            ok_t = ctx.tmask[g] & (ctx.tq[g] >= 0)
            tol = (tm * net.cfg.comb_ppm * 1e-6).clamp(min=0.003)
            tgt = mass_mp[s : s + chunk].float()[:, :, None] + ks[None, None, :]  # (c, P, K)
            tgt = torch.where(valid[s : s + chunk][:, :, None], tgt, torch.full_like(tgt, -1e6))
            hit = (tm[:, None, None, :] - tgt[..., None]).abs() <= tol[:, None, None, :]  # (c, P, K, N)
            matched[s : s + chunk] = hit.any(2).any(1) & ok_t
        cov = torch.zeros(n_groups, n, device=device).index_add_(0, mg, matched.float())
        size = torch.zeros(n_groups, device=device).index_add_(0, mg, torch.ones(len(mg), device=device))
        return (1.0 - cov / size.clamp(min=1)[:, None]).to(ctx.h.dtype)


def candidate_scores3(net: SheetNet3, ctx: Ctx, store: SheetStore3, groups: list[list[int]],
                      device, max_pairs: int = 800) -> list[torch.Tensor]:  # fmt: skip
    """Per group (true first, then rivals): (n_members,) scores = temperature * mean logit of each
    candidate's own cells; ``ctx`` holds one spectrum summary per group."""
    cb = collate_groups(store, groups, max_pairs)
    e, mass = net.pieces(store, cb, device)
    if getattr(net.cfg, "comb_idf", False) and ctx.tq is not None:
        ctx.tidf = rival_idf(net, ctx, mass.view(len(cb["mol_group"]), -1),
                             torch.as_tensor(cb["valid"], device=device), cb["mol_group"], len(groups))  # fmt: skip
    cp = torch.as_tensor(cb["cell_p"], device=device, dtype=torch.long)
    cc = torch.as_tensor(cb["cell_c"], device=device, dtype=torch.long)
    cm = torch.as_tensor(cb["cell_m"], device=device, dtype=torch.long)
    is_pair = cc >= 0
    ccs = cc.clamp(min=0)
    mol_group = torch.as_tensor(cb["mol_group"], device=device, dtype=torch.long)
    lw = torch.as_tensor(cb["logw"], device=device, dtype=torch.float32).reshape(-1)
    cells = {"ex": mol_group[cm], "p": e[cp], "q": e[ccs], "is_pair": is_pair,
             "loss": mass[cp] - mass[ccs], "mass_p": mass[cp], "mass_q": mass[ccs],
             "logw_p": lw[cp], "logw_q": lw[ccs]}  # fmt: skip
    logit = net.judge(ctx, cells)
    if net.training and getattr(net.cfg, "annot_head", False) and ctx.tq is not None:
        # fragment annotation on the true candidate's pieces (member 0 of each group): label =
        # a fragment peak at piece + k * H (the comb), predicted without the comb
        first = torch.as_tensor(np.cumsum([0, *cb["group_sizes"][:-1]]), device=device)
        sel = (~is_pair) & torch.isin(cm, first)
        if sel.any():
            ex_s = mol_group[cm[sel]]
            with torch.no_grad():
                if getattr(net.cfg, "annot_height", False) and ctx.trel is not None:
                    ks = torch.tensor(net.cfg.comb_k, device=device, dtype=torch.float32) * M_H
                    lab = net._comb_at(ctx, ex_s, mass[cp[sel]], ks, feat="rel").amax(-1).float()  # height
                else:
                    lab = (net._comb(ctx, ex_s, mass[cp[sel]])[:, : len(net.cfg.comb_k)].amax(-1) > 0).float()
            pred = net.annot_logits(ctx, ex_s, e[cp[sel]])
            net._annot_loss = nn.functional.binary_cross_entropy_with_logits(pred.float(), lab)
            net._annot_pos = float(lab.mean())
    n_mol = len(cb["mol_group"])
    s = torch.zeros(n_mol, device=device, dtype=logit.dtype).index_add_(0, cm, logit)
    cnt = torch.zeros(n_mol, device=device, dtype=logit.dtype).index_add_(
        0, cm, torch.ones_like(logit)
    )
    score = s / cnt.clamp(min=1) * torch.exp(net.log_temp) * 10.0
    return list(torch.split(score, cb["group_sizes"].tolist()))


def candidate_scores3_sum(net, ctx_each: Ctx, store, idxs: list[int], device) -> torch.Tensor:
    """One molecule, several spectra: sum over spectra of the per-spectrum scores."""
    out = None
    for j in range(ctx_each.shape[0]):
        sc = candidate_scores3(net, ctx_each[j : j + 1], store, [idxs], device)[0]
        out = sc if out is None else out + sc
    return out


_ = _bin  # (re-exported for the scorer)

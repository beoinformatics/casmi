"""SheetNet: spectrum matrix in, answer sheet out (8 Dec 2026; design in EXPERIMENTS.md).

Input: every peak of every spectrum of a molecule as a token (integer-Dalton bin embedding +
mass-defect bin embedding + intensity features + the spectrum's adduct / polarity / instrument /
collision-energy conditioning). A precursor token leads each spectrum. Attention between two
tokens carries a learned bias indexed by their signed integer mass difference, so the model
reads the full peak-difference matrix sparsely (only present pairs). The precursor token's
final state, averaged over the molecule's spectra, is the summary ``h``.

Output: a cell judge. A piece is a heavy-atom composition (casmi.sheets); its embedding is a
linear map of its element counts plus the shared mass-bin embedding at its mass. The judge
scores a diagonal cell (piece present) from (h, e_p) and a containment cell (p -> q by one cut)
from (h, e_p, e_q, mass-bin of the loss). A candidate's score is the log-likelihood of its own
cells plus log(1 - p) over the cells its rivals have and it lacks: a likelihood ratio among the
candidates of one mass window, used both as the training objective (listwise over the true
structure and its hard negatives) and at inference.
"""

from __future__ import annotations

import math
from pathlib import Path
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from casmi import chem
from casmi.models import featurize as feat
from casmi.sheets import ELEMENTS

N_BINS = 1600  # integer-Dalton bins 0..1599 (precursors up to ~1,200 Da, dimers clipped)
N_DIFF = 2 * N_BINS - 1  # signed differences -1599..1599


@dataclass
class SheetNetConfig:
    d: int = 256
    heads: int = 8
    layers: int = 4
    ff: int = 512
    dropout: float = 0.1
    defect_bins: int = 100
    judge_hidden: int = 256
    max_peaks: int = 64

    def to_dict(self) -> dict:
        return asdict(self)


class _Layer(nn.Module):
    """Pre-norm transformer layer with an additive per-head attention bias (B, H, N, N)."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias, key_mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, self.dk).unbind(2)
        att = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.dk) + bias
        att = att.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        att = self.drop(att.softmax(-1))
        y = torch.einsum("bhij,bjhd->bihd", att, v).reshape(b, n, d)
        x = x + self.drop(self.o(y))
        return x + self.drop(self.ff(self.n2(x)))


class SheetNet(nn.Module):
    def __init__(self, cfg: SheetNetConfig = SheetNetConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.mass_emb = nn.Embedding(N_BINS, d)  # shared by peaks, precursor, pieces, losses
        self.defect_emb = nn.Embedding(cfg.defect_bins, d)
        self.int_proj = nn.Linear(4, d)  # sqrt(I), log, is-base-peak, is-precursor-token
        self.adduct_emb = nn.Embedding(len(feat.ADDUCTS), d)
        self.mode_emb = nn.Embedding(2, d)
        self.inst_emb = nn.Embedding(len(feat.INSTRUMENTS), d)
        self.ce_proj = nn.Linear(9, d)  # Fourier features of the collision energy (+ unknown flag)
        self.diff_bias = nn.Embedding(N_DIFF, cfg.heads)
        self.layers = nn.ModuleList(
            [_Layer(d, cfg.heads, cfg.ff, cfg.dropout) for _ in range(cfg.layers)]
        )
        self.norm = nn.LayerNorm(d)
        # pieces
        self.count_proj = nn.Linear(len(ELEMENTS), d)
        self.piece_off = nn.Parameter(torch.zeros(d))
        self.loss_off = nn.Parameter(torch.zeros(d))
        jh = cfg.judge_hidden
        self.judge_diag = nn.Sequential(nn.Linear(3 * d, jh), nn.GELU(), nn.Linear(jh, jh),
                                        nn.GELU(), nn.Linear(jh, 1))  # fmt: skip
        self.judge_pair = nn.Sequential(nn.Linear(5 * d, jh), nn.GELU(), nn.Linear(jh, jh),
                                        nn.GELU(), nn.Linear(jh, 1))  # fmt: skip
        nn.init.zeros_(self.diff_bias.weight)
        # carrier-neutralised bins: ion m/z - adduct offset puts the precursor at the neutral mass
        # and a piece at the same bin in every mode / adduct ("other" adducts: no shift)
        off = [chem.parse_adduct(a).offset if a != "other" else 0.0 for a in feat.ADDUCTS]
        self.register_buffer("adduct_offset", torch.tensor(off, dtype=torch.float32))

    # ---- spectrum side -------------------------------------------------------------------
    @staticmethod
    def _ce_features(ce: torch.Tensor) -> torch.Tensor:
        known = (ce >= 0).float()
        x = torch.where(ce >= 0, ce, torch.zeros_like(ce)) / 100.0
        freqs = torch.tensor([1, 2, 4, 8], dtype=x.dtype, device=x.device) * math.pi
        ang = x[..., None] * freqs
        return torch.cat([ang.sin(), ang.cos(), known[..., None]], -1)

    def encode(self, peaks, mask, adduct, mode, instrument, ce, precursor_mz):
        """peaks (S, P, 2) m/z + relative intensity, mask (S, P); meta (S,). Returns (S, d):
        one summary per spectrum (the precursor token's state)."""
        s, p, _ = peaks.shape
        mz, it = peaks[..., 0], peaks[..., 1]
        # precursor token first
        mz_all = torch.cat([precursor_mz[:, None], mz], 1)
        it_all = torch.cat([torch.zeros_like(precursor_mz[:, None]), it], 1)
        m_all = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        shifted = mz_all - self.adduct_offset[adduct][:, None]
        bins = shifted.round().long().clamp(0, N_BINS - 1)
        defect = (
            ((mz_all - mz_all.floor()) * self.cfg.defect_bins)
            .long()
            .clamp(0, self.cfg.defect_bins - 1)
        )
        is_base = (it_all >= it_all.max(1, keepdim=True).values - 1e-6).float() * m_all.float()
        is_prec = torch.zeros_like(it_all)
        is_prec[:, 0] = 1.0
        intf = torch.stack([it_all.clamp(min=0).sqrt(), (it_all + 1e-3).log() / 7.0, is_base,
                            is_prec], -1)  # fmt: skip
        x = self.mass_emb(bins) + self.defect_emb(defect) + self.int_proj(intf)
        cond = (self.adduct_emb(adduct) + self.mode_emb(mode) + self.inst_emb(instrument)
                + self.ce_proj(self._ce_features(ce)))  # fmt: skip
        x = x + cond[:, None, :]
        diff = (bins[:, :, None] - bins[:, None, :] + (N_BINS - 1)).clamp(0, N_DIFF - 1)
        bias = self.diff_bias(diff).permute(0, 3, 1, 2)  # (S, H, N, N)
        for layer in self.layers:
            x = layer(x, bias, m_all)
        return self.norm(x[:, 0])

    def summarise(self, batch: dict) -> torch.Tensor:
        """batch: peaks (B, K, P, 2), mask (B, K, P), smask (B, K), meta (B, K). Returns h (B, d):
        mean of the per-spectrum summaries over the molecule's present spectra."""
        b, k = batch["smask"].shape
        flat = {key: batch[key].reshape(b * k, *batch[key].shape[2:])
                for key in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz")}  # fmt: skip
        present = batch["smask"].reshape(-1)
        if b * k == 0:
            return torch.zeros(
                b, self.cfg.d, device=present.device, dtype=self.mass_emb.weight.dtype
            )
        hs = torch.zeros(b * k, self.cfg.d, device=present.device, dtype=self.mass_emb.weight.dtype)
        idx = present.nonzero().squeeze(1)
        hs[idx] = self.encode(**{key: v[idx] for key, v in flat.items()})
        hs = hs.view(b, k, -1)
        w = batch["smask"].float()[..., None]
        return (hs * w).sum(1) / w.sum(1).clamp(min=1.0)

    def summarise_each(self, batch: dict) -> torch.Tensor:
        """Per-spectrum summaries (n_present, d) of a one-molecule batch (B = 1)."""
        b, k = batch["smask"].shape
        flat = {key: batch[key].reshape(b * k, *batch[key].shape[2:])
                for key in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz")}  # fmt: skip
        idx = batch["smask"].reshape(-1).nonzero().squeeze(1)
        return self.encode(**{key: v[idx] for key, v in flat.items()})

    # ---- molecule side ---------------------------------------------------------------------
    def piece(self, counts: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        """counts (M, 9) heavy-atom element counts, mass (M,) heavy-atom mass -> (M, d)."""
        bins = mass.round().long().clamp(0, N_BINS - 1)
        return self.count_proj(counts.float() / 10.0) + self.mass_emb(bins) + self.piece_off

    def judge(self, h: torch.Tensor, cells: dict) -> torch.Tensor:
        """Logits for a list of cells. cells: 'ex' (C,) example index into h; 'p' (C, d) piece
        embeddings; 'q' (C, d) child embeddings or None for diagonal cells; 'loss' (C,) mass of
        the loss (p - q) for pair cells; 'is_pair' (C,) bool. Returns (C,)."""
        hc = h[cells["ex"]]
        out = torch.empty(len(hc), device=h.device, dtype=h.dtype)
        d = ~cells["is_pair"]
        if d.any():
            out[d] = self.judge_diag(
                torch.cat([hc[d], cells["p"][d], hc[d] * cells["p"][d]], -1)
            ).squeeze(-1)
        pr = cells["is_pair"]
        if pr.any():
            lo = (
                self.mass_emb(cells["loss"][pr].round().long().clamp(0, N_BINS - 1)) + self.loss_off
            )
            e_p, e_q = cells["p"][pr], cells["q"][pr]
            out[pr] = self.judge_pair(
                torch.cat([hc[pr], e_p, e_q, lo, hc[pr] * (e_p - e_q)], -1)
            ).squeeze(-1)
        return out


# ---- sheets store and cell batching -----------------------------------------------------------


class SheetStore:
    """artifacts/sheets/{sheets,compositions}.parquet in flat arrays; sheets keyed by ik14."""

    def __init__(self, path: str = "artifacts/sheets"):
        comp = pd.read_parquet(f"{path}/compositions.parquet")
        cols = list(ELEMENTS) + (["H"] if "H" in comp.columns else [])  # v2 tables carry H
        self.counts = np.ascontiguousarray(comp[cols].to_numpy(np.int16))
        self.mass = np.ascontiguousarray(comp.mass.to_numpy(np.float32))
        self.names = comp.name.tolist()
        self.extra: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if (
            Path(path) / "p_val.npy"
        ).exists():  # flat memory-mapped copy (scripts/sheets_to_npy.py)
            self.ik14 = np.load(f"{path}/ik14.npy")
            self.p_off, self.r_off = np.load(f"{path}/p_off.npy"), np.load(f"{path}/r_off.npy")
            self.p_val = np.load(f"{path}/p_val.npy", mmap_mode="r")
            self.r_val = np.load(f"{path}/r_val.npy", mmap_mode="r")
        else:
            t = pq.read_table(f"{path}/sheets.parquet")
            self.ik14 = t.column("ik14").to_numpy(zero_copy_only=False)
            pcs, prs = t.column("pieces"), t.column("pairs")
            self.p_off = np.asarray(pcs.combine_chunks().offsets)
            self.p_val = np.asarray(pcs.combine_chunks().values)
            self.r_off = np.asarray(prs.combine_chunks().offsets)
            self.r_val = np.asarray(prs.combine_chunks().values)
        self.index = {str(k): i for i, k in enumerate(self.ik14)}

    def __len__(self) -> int:
        return len(self.ik14)

    def add(self, key: str, sh) -> int:
        """Append a casmi.sheets.Sheet (candidates outside the table); returns its index."""
        names = (
            {n: i for i, n in enumerate(self.names)}
            if not hasattr(self, "_name_idx")
            else self._name_idx
        )
        self._name_idx = names
        ids = []
        for n, c, m in zip(sh.pieces, sh.counts, sh.mass, strict=True):
            if n not in names:
                names[n] = len(names)
                self.counts = np.vstack([self.counts, c[None].astype(np.int16)])
                self.mass = np.append(self.mass, np.float32(m))
                self.names.append(n)
            ids.append(names[n])
        ids = np.asarray(ids, np.int32)
        self.extra[len(self.ik14) + len(self.extra)] = (ids, sh.pairs.astype(np.int32))
        i = len(self.ik14) + len(self.extra) - 1
        self.index[key] = i
        return i

    def cells_of(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(pieces (P,) composition ids, pairs (E, 2) composition ids (parent, child))."""
        if i >= len(self.ik14):
            pieces, pr = self.extra[i]
            return pieces, pieces[pr]
        pieces = np.asarray(self.p_val[self.p_off[i] : self.p_off[i + 1]])
        pr = np.asarray(self.r_val[self.r_off[i] : self.r_off[i + 1]]).reshape(-1, 2)
        return pieces, pieces[pr]


def group_cells(store: SheetStore, groups: list[list[int]], max_cells: int = 0):
    """For each group of sheet indices (true first, then rivals): the union of their cells and
    each member's membership. Returns a dict of numpy arrays for SheetNet.judge plus
    'member' (n_members_total, ) group-aligned membership as a list of (C_g,) bool arrays."""
    ex, p_id, q_id, is_pair, member, cells_per_group = [], [], [], [], [], []
    for g, idxs in enumerate(groups):
        keys: dict[tuple[int, int], int] = {}
        mem = []
        sets = []
        for i in idxs:
            pieces, pairs = store.cells_of(i)
            cells = [(int(c), int(c)) for c in pieces] + [(int(a), int(b)) for a, b in pairs]
            sets.append(cells)
            for c in cells:
                keys.setdefault(c, len(keys))
        if max_cells and len(keys) > max_cells:  # keep the true structure's cells and a sample
            own = set(sets[0])
            rest = [c for c in keys if c not in own]
            rng = np.random.default_rng(len(keys))
            keep = list(own) + [
                rest[j]
                for j in rng.choice(len(rest), size=max(0, max_cells - len(own)), replace=False)
            ]
            keys = {c: j for j, c in enumerate(keep)}
        n = len(keys)
        for cells in sets:
            m = np.zeros(n, bool)
            m[[keys[c] for c in cells if c in keys]] = True
            mem.append(m)
        member.append(mem)
        cells_per_group.append(n)
        for a, b in keys:
            ex.append(g)
            p_id.append(a)
            q_id.append(b)
            is_pair.append(a != b)
    return {"ex": np.array(ex, np.int64), "p_id": np.array(p_id, np.int64),
            "q_id": np.array(q_id, np.int64), "is_pair": np.array(is_pair, bool),
            "member": member, "n_cells": np.array(cells_per_group, np.int64)}  # fmt: skip


def candidate_scores(
    net: SheetNet, h: torch.Tensor, store: SheetStore, gc: dict, device
) -> list[torch.Tensor]:
    """Per group: (n_members,) candidate log-likelihood-ratio scores (true first)."""
    p_id = torch.as_tensor(gc["p_id"], device=device)
    q_id = torch.as_tensor(gc["q_id"], device=device)
    counts = torch.as_tensor(store.counts, device=device)
    mass = torch.as_tensor(store.mass, device=device)
    e_p = net.piece(counts[p_id], mass[p_id])
    e_q = net.piece(counts[q_id], mass[q_id])
    cells = {"ex": torch.as_tensor(gc["ex"], device=device), "p": e_p, "q": e_q,
             "loss": mass[p_id] - mass[q_id], "is_pair": torch.as_tensor(gc["is_pair"], device=device),
             "mass_p": mass[p_id], "mass_q": mass[q_id]}  # fmt: skip
    logit = net.judge(h, cells)
    lp, lnp = F.logsigmoid(logit), F.logsigmoid(-logit)
    out, start = [], 0
    for g, mems in enumerate(gc["member"]):
        n = int(gc["n_cells"][g])
        lp_g, lnp_g = lp[start : start + n], lnp[start : start + n]
        m = torch.as_tensor(np.stack(mems), device=device)  # (n_members, n)
        s = (m * lp_g[None] + (~m) * lnp_g[None]).sum(1)
        if hasattr(net, "finalize_scores"):  # v2: union-size normalisation + temperature
            s = net.finalize_scores(s, n)
        out.append(s)
        start += n
    return out


def candidate_scores_sum(
    net: SheetNet, hs: torch.Tensor, store: SheetStore, gc: dict, device
) -> torch.Tensor:
    """One group, several spectra: (n_members,) sum over spectra of the per-spectrum candidate
    log-likelihood ratios (per-spectrum training, v1: each spectrum votes independently)."""
    out = None
    for j in range(hs.shape[0]):
        sc = candidate_scores(net, hs[j : j + 1], store, gc, device)[0]
        out = sc if out is None else out + sc
    return out


def load_sheetnet(path: str, device) -> SheetNet:
    """A SheetNet or SheetNet2 checkpoint (by its training args' arch), in eval mode."""
    ck = torch.load(path, map_location=device, weights_only=False)  # own checkpoint (cfg, args)
    arch = (ck.get("args") or {}).get("arch")
    if arch == "v3":
        from casmi.models.sheetnet3 import SheetNet3, SheetNet3Config

        net = SheetNet3(SheetNet3Config(**ck["cfg"]))
        net.molecule_aware = True
    elif arch == "v2":
        from casmi.models.sheetnet2 import SheetNet2, SheetNet2Config

        net = SheetNet2(SheetNet2Config(**ck["cfg"]))
    else:
        net = SheetNet(SheetNetConfig(**ck["cfg"]))
    net.load_state_dict(ck["state"])
    net.ckpt_args = ck.get("args") or {}
    return net.to(device).eval()

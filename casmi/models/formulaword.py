"""Formula-word model (meta/plan_formula_words.md): molecule -> distribution over its heavy-atom
compositions ("words", casmi.formula_words) and, per word, over the ion's H count.

- GNN over the heavy atoms (casmi.models.fragapp.FragAppearance; warm start from Learned Physics).
- Word tokens: composition, neutral loss, carrier, mass, H range; plus spectrum context
  (collision energy, adduct, instrument, polarity).
- Cross-attention word -> atom states: the only bridge from structure to peak (isomers share
  the vocabulary). A rearranged ion is attention over non-contiguous atoms.
- Heads: one logit per word, softmaxed over words + an 'unexplained' slot (one budget per
  spectrum); per word a discretised Gaussian over its allowed H counts with a parity bias
  (even- vs odd-electron ions), so H needs 3 numbers per word instead of a softmax over ~60.

Scoring a spectrum (``spectrum_ll``): sum over measured peaks of share x log(predicted share at
the peak), the predicted share being the sum over the peak's (word, H) alternatives of
p(word) p(H | word); unexplained peaks use p(unexplained). Floor EPS as Learned Physics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.bondtable import energy_per_dof
from casmi.chem import TEST_ADDUCTS
from casmi.formula_words import M_H, Vocab, annotate, dbe, vocabulary
from casmi.models.featurize import INSTRUMENTS
from casmi.models.fragapp import FragAppearance, mol_graph

EPS = 1e-3
N_FREQ = 8
N_WORD_FEAT = 9 * 3 + 2 + 2 * N_FREQ + 5
N_CTX = 2 + len(TEST_ADDUCTS) + len(INSTRUMENTS) + 1
H_LEN = 160  # allowed H counts per word are clipped to this many values


@dataclass
class WordConfig:
    d: int = 256
    gnn_layers: int = 4
    cross_layers: int = 2
    heads: int = 8
    dropout: float = 0.1
    max_words: int = 1024  # training cap per spectrum (lightest neutral losses first)
    # v2 (user, 2026-11-24): breakdown curve per word over log energy per vibrational mode, as
    # Learned Physics: log strength = h - ((log x - mu) / w)^2, h_unknown without an energy.
    # Energy then acts only through the curve (and a small input to the H head).
    curve: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ---- featurisation (numpy, data workers) --------------------------------------------------


def word_features(v: Vocab) -> np.ndarray:
    """(K, N_WORD_FEAT) float32."""
    c = v.counts.astype(np.float32)
    loss = v.loss().astype(np.float32)
    mid = (v.base + 0.5 * (v.hmin + v.hmax) * M_H).astype(np.float32)
    freqs = 2.0 ** np.arange(N_FREQ, dtype=np.float32) * np.pi / 1000.0
    ang = mid[:, None] * freqs[None, :]
    frac = c.sum(1) / max(float(v.s_counts.sum()), 1.0)
    return np.concatenate(
        [
            c / 10.0,
            loss / 10.0,
            np.log1p(c),
            v.carrier[:, None].astype(np.float32),
            np.full((len(v), 1), v.charge, np.float32),
            np.sin(ang),
            np.cos(ang),
            mid[:, None] / 1000.0,
            v.hmin[:, None] / 50.0,
            v.hmax[:, None] / 50.0,
            c.sum(1, keepdims=True) / 30.0,
            frac[:, None],
        ],
        1,
    ).astype(np.float32)


def context(
    ce: float, adduct: str, instrument: int, positive: bool, energy: bool = True
) -> np.ndarray:
    """``energy`` False (curve models): the energy columns stay 0; it acts through the curve."""
    known = np.isfinite(ce) and ce > 0
    v = np.zeros(N_CTX, np.float32)
    if energy:
        v[0] = np.log(ce) / 4.0 if known else 0.0
        v[1] = float(known)
    v[2 + TEST_ADDUCTS.index(adduct)] = 1.0
    v[2 + len(TEST_ADDUCTS) + int(instrument)] = 1.0
    v[-1] = float(positive)
    return v


def spectrum_example(
    smiles: str, formula: str, mz, share, prec: float, adduct: str, ce: float, instrument: int,
    positive: bool, max_words: int = 1024, graph=None, curve: bool = False,
) -> dict | None:  # fmt: skip
    """Everything the model needs for one (candidate, spectrum) pair, or None (unusable).
    ``share``: the measured peaks' shares (renormalised here over the given peaks)."""
    g = graph if graph is not None else mol_graph(smiles)
    if g is None:
        return None
    x = np.nan
    if np.isfinite(ce) and ce > 0:
        from rdkit import Chem

        m = Chem.MolFromSmiles(smiles)
        if m is not None:  # all atoms incl. H, as Learned Physics (FragTable.n_all)
            n_all = m.GetNumAtoms() + sum(a.GetTotalNumHs() for a in m.GetAtoms())
            x = energy_per_dof(ce, prec, n_all)
    try:
        v = vocabulary(formula, prec, adduct, max_words=max_words)
    except ValueError:
        return None
    if not len(v):
        return None
    mz, q = np.asarray(mz, np.float64), np.asarray(share, np.float64)
    if q.sum() <= 0:
        return None
    q = q / q.sum()
    a = annotate(v, mz)
    w = q[a.peak] / np.maximum(a.n_alt[a.peak], 1)  # a peak's share split over alternatives
    t_word = np.bincount(a.word, weights=w, minlength=len(v)).astype(np.float32)
    return {
        "graph": g,
        "feat": word_features(v),
        "hmin": v.hmin.astype(np.int64),
        "hmax": np.minimum(v.hmax, v.hmin + H_LEN - 1).astype(np.int64),
        "dbe0": dbe(v.counts, 0).astype(np.float32),  # dbe(h) = dbe0 - h / 2
        "t_word": t_word,
        "t_unexpl": np.float32(q[a.n_alt == 0].sum()),
        "alt_peak": a.peak.astype(np.int64),
        "alt_word": a.word.astype(np.int64),
        "alt_h": a.h.astype(np.int64),
        "alt_w": w.astype(np.float32),
        "q": q.astype(np.float32),
        "unexpl_peak": (a.n_alt == 0),
        "ctx": context(ce, adduct, instrument, positive, energy=not curve),
        "logx": np.float32(np.log(x) if np.isfinite(x) and x > 0 else 0.0),
        "known": bool(np.isfinite(x) and x > 0),
    }


def collate(items: list[dict]) -> dict:
    """Pad a list of spectrum_example dicts into a batch (numpy -> torch)."""
    b = len(items)
    n_at = [it["graph"][0].shape[0] for it in items]
    k = max(len(it["feat"]) for it in items)
    p = max(len(it["q"]) for it in items)
    atoms = np.concatenate([it["graph"][0] for it in items])
    offs = np.concatenate([[0], np.cumsum(n_at)])
    edges = np.concatenate([it["graph"][1] + offs[i] for i, it in enumerate(items)])
    bonds = np.concatenate([it["graph"][2] for it in items])
    out = {
        "atoms": torch.as_tensor(atoms).long(),
        "edges": torch.as_tensor(edges).long(),
        "bonds": torch.as_tensor(bonds).long(),
        "n_atoms": torch.as_tensor(n_at),
        "feat": torch.zeros(b, k, N_WORD_FEAT),
        "wmask": torch.zeros(b, k, dtype=torch.bool),
        "hmin": torch.zeros(b, k, dtype=torch.long),
        "hmax": torch.zeros(b, k, dtype=torch.long),
        "dbe0": torch.zeros(b, k),
        "t_word": torch.zeros(b, k),
        "t_unexpl": torch.zeros(b),
        "q": torch.zeros(b, p),
        "unexpl_peak": torch.zeros(b, p, dtype=torch.bool),
        "ctx": torch.as_tensor(np.stack([it["ctx"] for it in items])),
        "logx": torch.as_tensor(np.array([it["logx"] for it in items], np.float32)),
        "known": torch.as_tensor(np.array([it["known"] for it in items], bool)),
    }
    alts = []
    for i, it in enumerate(items):
        kk, pp = len(it["feat"]), len(it["q"])
        out["feat"][i, :kk] = torch.as_tensor(it["feat"])
        out["wmask"][i, :kk] = True
        for key in ("hmin", "hmax", "dbe0", "t_word"):
            out[key][i, :kk] = torch.as_tensor(it[key])
        out["t_unexpl"][i] = float(it["t_unexpl"])
        out["q"][i, :pp] = torch.as_tensor(it["q"])
        out["unexpl_peak"][i, :pp] = torch.as_tensor(it["unexpl_peak"])
        alts.append(
            np.stack(
                [np.full(len(it["alt_word"]), i), it["alt_peak"], it["alt_word"], it["alt_h"]], 1
            )
        )
    al = np.concatenate(alts) if alts else np.zeros((0, 4), np.int64)
    out["alt"] = torch.as_tensor(al).long()  # (A, 4): batch, peak, word, h
    out["alt_w"] = torch.as_tensor(np.concatenate([it["alt_w"] for it in items])).float()
    return out


# ---- network ---------------------------------------------------------------------------------


class CrossBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, w, h, amask):
        kv = self.nk(h)
        o, _ = self.att(self.nq(w), kv, kv, key_padding_mask=~amask, need_weights=False)
        w = w + self.drop(o)
        return w + self.drop(self.ff(w))


class WordModel(nn.Module):
    def __init__(self, cfg: WordConfig | None = None):
        super().__init__()
        cfg = cfg or WordConfig()
        self.cfg = cfg
        d = cfg.d
        self.gnn = FragAppearance(d, cfg.gnn_layers, cfg.dropout)  # atom_states only
        self.word_in = nn.Sequential(nn.Linear(N_WORD_FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.ctx_in = nn.Sequential(nn.Linear(N_CTX, d), nn.GELU(), nn.Linear(d, d))
        self.cross = nn.ModuleList(
            CrossBlock(d, cfg.heads, cfg.dropout) for _ in range(cfg.cross_layers)
        )
        self.norm = nn.LayerNorm(d)
        self.inten = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4 if cfg.curve else 1))
        if cfg.curve:  # h, mu, log w, h_unknown; start as Learned Physics' curve head
            with torch.no_grad():
                self.inten[-1].bias.copy_(torch.tensor([0.0, 2.5, 0.3, -0.5]))
            self.e_h = nn.Linear(2, d)  # energy into the H head (combs shift with energy)
        self.hhead = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3)
        )  # mu, log sigma, parity
        self.unexpl = nn.Linear(N_CTX, 1)
        nn.init.zeros_(self.hhead[-1].weight)
        nn.init.zeros_(self.hhead[-1].bias)

    def load_gnn(self, state: dict) -> int:
        """Warm start: the GNN of a Learned Physics checkpoint state (atom/bond embeddings,
        message-passing MLPs). Returns the number of tensors loaded."""
        keep = {
            k: v for k, v in state.items() if k.split(".")[0] in ("atom_emb", "bond_emb", "mlps")
        }
        self.gnn.load_state_dict(keep, strict=False)
        return len(keep)

    def forward(self, b: dict):
        h = self.gnn.atom_states(b["atoms"], b["edges"], b["bonds"])
        n_at = b["n_atoms"].tolist()
        nmax = max(n_at)
        hp = h.new_zeros(len(n_at), nmax, h.shape[1])
        amask = torch.zeros(len(n_at), nmax, dtype=torch.bool, device=h.device)
        o = 0
        for i, n in enumerate(n_at):
            hp[i, :n], amask[i, :n] = h[o : o + n], True
            o += n
        ctx = b["ctx"]
        w = self.word_in(b["feat"]) + self.ctx_in(ctx)[:, None]
        for blk in self.cross:
            w = blk(w, hp, amask)
        w = self.norm(w)
        if self.cfg.curve:
            h_, mu, logw, h_unk = self.inten(w).unbind(-1)
            lx, kn = b["logx"][:, None], b["known"][:, None]
            lk = h_ - ((lx - mu) / torch.exp(logw).clamp(min=0.05)) ** 2
            logit = torch.where(kn, lk, h_unk).masked_fill(~b["wmask"], -1e4)
            ein = torch.stack([b["logx"] * b["known"].float(), b["known"].float()], -1)
            w_h = w + self.e_h(ein)[:, None]
        else:
            logit = self.inten(w).squeeze(-1).masked_fill(~b["wmask"], -1e4)
            w_h = w
        u = self.unexpl(ctx).squeeze(-1)
        logz = torch.logsumexp(torch.cat([logit, u[:, None]], 1), 1)
        log_pw = logit - logz[:, None]  # (B, K)
        log_pu = u - logz  # (B,)
        hp_ = self.hhead(w_h)  # (B, K, 3)
        return log_pw, log_pu, hp_

    @staticmethod
    def log_ph(hpar, hmin, hmax, dbe0, words_b, words_k, hs):
        """log p(h | word) for the given (batch, word, h) triples, normalised over the word's
        allowed range: discretised Gaussian (centre = mid-range + offset x half-range) plus a
        parity bias for even-electron ions (half-integer DBE)."""
        p = hpar[words_b, words_k]  # (A, 3)
        lo, hi = hmin[words_b, words_k], hmax[words_b, words_k]
        mid, half = (lo + hi).float() / 2, ((hi - lo).float() / 2).clamp(min=1.0)
        mu = mid + p[:, 0] * half
        sig = (F.softplus(p[:, 1]) + 0.5) * 1.0
        grid = lo[:, None] + torch.arange(H_LEN, device=lo.device)[None, :]  # (A, L)
        ok = grid <= hi[:, None]
        d0 = dbe0[words_b, words_k][:, None]
        ee = ((2 * (d0 - grid.float() / 2)).round().long() % 2 != 0).float()  # half-integer DBE
        lg = -0.5 * ((grid.float() - mu[:, None]) / sig[:, None]) ** 2 + p[:, 2:3] * ee
        lg = lg.masked_fill(~ok, -1e4)
        lz = torch.logsumexp(lg, 1)
        j = (hs - lo).clamp(min=0, max=H_LEN - 1)
        return lg.gather(1, j[:, None]).squeeze(1) - lz


def losses(model: WordModel, b: dict, w_h: float = 1.0):
    """-> (word cross-entropy, H cross-entropy) per spectrum, averaged over the batch."""
    log_pw, log_pu, hpar = model(b)
    ce_w = -(b["t_word"] * log_pw).sum(1) - b["t_unexpl"] * log_pu
    al, aw = b["alt"], b["alt_w"]
    if len(al):
        lph = WordModel.log_ph(hpar, b["hmin"], b["hmax"], b["dbe0"], al[:, 0], al[:, 2], al[:, 3])
        ce_h = torch.zeros_like(ce_w).index_add_(0, al[:, 0], -aw * lph)
    else:
        ce_h = torch.zeros_like(ce_w)
    return ce_w.mean(), ce_h.mean() * w_h


def spectrum_ll(model: WordModel, b: dict) -> torch.Tensor:
    """(B,) log-likelihood of each spectrum's measured peaks under the predicted ion shares."""
    log_pw, log_pu, hpar = model(b)
    bsz, p = b["q"].shape
    al = b["alt"]
    pred = torch.zeros(bsz, p, device=log_pw.device)
    if len(al):
        lph = WordModel.log_ph(hpar, b["hmin"], b["hmax"], b["dbe0"], al[:, 0], al[:, 2], al[:, 3])
        m = torch.exp(log_pw[al[:, 0], al[:, 2]] + lph)
        pred = pred.index_put((al[:, 0], al[:, 1]), m, accumulate=True)
    pred = torch.where(b["unexpl_peak"], torch.exp(log_pu)[:, None].expand(-1, p), pred)
    return (b["q"] * torch.log(pred.clamp(min=EPS))).sum(1)

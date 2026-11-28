"""Spectrum and molecule encoders for the contrastive ranker (PyTorch).

SpectrumEncoder: peaks -> tokens [fourier(m/z), fourier(precursor - m/z), intensity] -> pre-norm
transformer with a CLS token that carries metadata (adduct, mode, instrument, CE, precursor) ->
L2-normalised embedding.
MolEncoder: Morgan bits -> MLP -> L2-normalised embedding.
fp16-safe (no bf16 assumptions): use torch.autocast(dtype=torch.float16) on T4/P100.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from casmi.models import featurize as feat


@dataclass(frozen=True)
class EncoderConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    n_fourier: int = 32  # frequencies per m/z feature
    mz_min_period: float = 0.01  # Da, finest resolved scale
    mz_max_period: float = 1000.0  # Da
    d_emb: int = 256  # shared embedding size
    fp_bits: int = 2048
    mol_hidden: int = 1024
    # cross-polarity matcher v2 (28 Nov): per peak also the neutral piece m/z - carrier for the
    # spectrum's adduct's two fragment carriers (casmi.candidates.library.FRAGMENT_CARRIERS), so a
    # fragment has the same input in both polarities; forward() then needs ``carriers`` (B, 2)
    piece_input: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Fourier(nn.Module):
    """sin/cos at log-spaced periods between min and max period (fixed, not learned)."""

    def __init__(self, n: int, min_period: float, max_period: float):
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), n)
        self.register_buffer("w", 2 * math.pi / periods, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (...,) -> (..., 2n)
        a = x.float().unsqueeze(-1) * self.w
        return torch.cat([a.sin(), a.cos()], dim=-1)


class SpectrumEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.fourier = Fourier(cfg.n_fourier, cfg.mz_min_period, cfg.mz_max_period)
        n_in = (8 if cfg.piece_input else 4) * cfg.n_fourier + 1
        self.peak_in = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(len(feat.ADDUCTS), d)
        self.mode = nn.Embedding(len(feat.MODES), d)
        self.instrument = nn.Embedding(len(feat.INSTRUMENTS), d)
        self.ce = nn.Linear(2, d)  # [ce/100, known]
        self.prec = nn.Linear(2 * cfg.n_fourier, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d,
            cfg.n_heads,
            cfg.d_ff,
            cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.d_emb)

    def forward(self, peaks, mask, adduct, mode, instrument, ce, precursor_mz, carriers=None):
        """peaks (B, P, 2), mask (B, P) bool; others (B,); carriers (B, 2) with piece_input.
        Returns (B, d_emb), L2-normalised."""
        mz, it = peaks[..., 0], peaks[..., 1]
        loss = (precursor_mz.unsqueeze(-1) - mz).clamp(min=0)
        parts = [self.fourier(mz), self.fourier(loss)]
        if self.cfg.piece_input:
            for c in (carriers[:, 0], carriers[:, 1]):
                parts.append(self.fourier((mz - c.unsqueeze(-1)).clamp(min=0)))
        x = torch.cat([*parts, it.unsqueeze(-1)], dim=-1)
        x = self.peak_in(x)
        known = (ce >= 0).float()
        meta = (
            self.adduct(adduct)
            + self.mode(mode)
            + self.instrument(instrument)
            + self.ce(torch.stack([ce.clamp(min=0) / 100.0, known], -1))
            + self.prec(self.fourier(precursor_mz))
        )
        cls = self.cls.expand(x.shape[0], -1, -1) + meta.unsqueeze(1)
        x = torch.cat([cls, x], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)  # True = ignore
        x = self.encoder(x, src_key_padding_mask=pad)
        return F.normalize(self.out(self.norm(x[:, 0])), dim=-1)


class MolEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.fp_bits, cfg.mol_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mol_hidden, cfg.mol_hidden),
            nn.GELU(),
            nn.Linear(cfg.mol_hidden, cfg.d_emb),
        )

    def forward(self, bits):  # (B, fp_bits) float -> (B, d_emb)
        return F.normalize(self.net(bits), dim=-1)


class ContrastiveModel(nn.Module):
    def __init__(self, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.cfg = cfg
        self.spec = SpectrumEncoder(cfg)
        self.mol = MolEncoder(cfg)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)


def info_nce(spec_emb, pos_emb, neg_emb, scale):
    """spec_emb (B, d); pos_emb (B, d); neg_emb (B, K, d) hard negatives per row.

    Candidates for row i: its positive, its own K hard negatives, and every other row's
    positive (in-batch negatives). Returns the mean cross-entropy.
    """
    b = spec_emb.shape[0]
    in_batch = spec_emb @ pos_emb.T  # (B, B), diagonal = positives
    hard = torch.einsum("bd,bkd->bk", spec_emb, neg_emb)  # (B, K)
    logits = torch.cat([in_batch, hard], dim=1) * scale
    target = torch.arange(b, device=spec_emb.device)
    return F.cross_entropy(logits.float(), target)

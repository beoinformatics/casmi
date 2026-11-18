"""Substructure model: formula-annotated peaks -> substructure bits (molecule and per peak).

Inverse model in the CSI:FingerID / MIST line, with one addition of our own: per-peak
supervision from depth-1 cleavages of the true structure (the proton-label pipeline), so the
peak tokens learn *which piece of a molecule* a fragment formula is, a local property that
transfers across scaffolds (the charge-side model reaches 0.93 on unseen scaffold families).

Tokens: one per peak, [fourier(m/z), fourier(precursor - m/z), intensity, fragment formula,
neutral-loss formula, ion type, ppm, ambiguity, explained flag], plus a CLS token carrying the
parent formula and metadata (adduct, mode, instrument, CE). Heads: CLS -> molecule Morgan bits
(2048); each peak token -> Morgan bits (1024) of the charged fragment and of the neutral piece.

Annotation depends on the formula, so at inference a spectrum is encoded once per distinct
candidate formula (casmi.annotate). fp16-safe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from casmi.annotate import ELEMENTS
from casmi.models import featurize as feat
from casmi.models.encoders import Fourier

N_EL = len(ELEMENTS)
N_ION = 4  # index into casmi.formula._ion_shifts (<= 3 entries) + 1 for "not explained"


@dataclass(frozen=True)
class SubformConfig:
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.1
    n_fourier: int = 32
    mol_bits: int = 2048
    frag_bits: int = 1024

    def to_dict(self) -> dict:
        return asdict(self)


def _formula_feats(counts: torch.Tensor) -> torch.Tensor:
    """(..., N_EL) counts -> log1p counts plus presence flags."""
    c = counts.float()
    return torch.cat([torch.log1p(c), (c > 0).float()], dim=-1)


class SubformModel(nn.Module):
    def __init__(self, cfg: SubformConfig = SubformConfig()):
        super().__init__()
        self.cfg = cfg
        d, nf = cfg.d_model, cfg.n_fourier
        self.fourier = Fourier(nf, 0.01, 1000.0)
        self.peak_in = nn.Sequential(
            nn.Linear(4 * nf + 1 + 4 * N_EL + 3, d), nn.GELU(), nn.Linear(d, d)
        )
        self.ion = nn.Embedding(N_ION, d)
        self.adduct = nn.Embedding(len(feat.ADDUCTS), d)
        self.mode = nn.Embedding(len(feat.MODES), d)
        self.instrument = nn.Embedding(len(feat.INSTRUMENTS), d)
        self.ce = nn.Linear(2, d)
        self.parent = nn.Sequential(nn.Linear(2 * N_EL + 2 * nf, d), nn.GELU(), nn.Linear(d, d))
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
        self.mol_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.mol_bits))
        self.frag_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * cfg.frag_bits))

    def forward(self, b: dict):
        """b: mz, it, ok, counts, loss, ion, ppm, n_alt (B, P[, N_EL]); parent (B, N_EL);
        precursor_mz, adduct, mode, instrument, ce (B,). Returns (mol_logits (B, mol_bits),
        frag_logits (B, P, 2 * frag_bits): charged-fragment bits then neutral-piece bits)."""
        mz, it, ok = b["mz"], b["it"].float(), b["ok"]
        mask = it > 0
        rel = (b["precursor_mz"].unsqueeze(-1) - mz).clamp(min=0)
        x = torch.cat(
            [
                self.fourier(mz),
                self.fourier(rel),
                it.unsqueeze(-1),
                _formula_feats(b["counts"]),
                _formula_feats(b["loss"]),
                ok.float().unsqueeze(-1),
                (b["ppm"].float().clamp(-20, 20) / 10).unsqueeze(-1),
                torch.log1p(b["n_alt"].float()).unsqueeze(-1),
            ],
            dim=-1,
        )
        ion = torch.where(
            ok, b["ion"].long().clamp(min=0), torch.full_like(b["ion"].long(), N_ION - 1)
        )
        x = self.peak_in(x) + self.ion(ion)
        ce = b["ce"].float()
        meta = (
            self.adduct(b["adduct"])
            + self.mode(b["mode"])
            + self.instrument(b["instrument"])
            + self.ce(torch.stack([ce.clamp(min=0) / 100.0, (ce >= 0).float()], -1))
            + self.parent(
                torch.cat([_formula_feats(b["parent"]), self.fourier(b["precursor_mz"])], -1)
            )
        )
        cls = self.cls.expand(x.shape[0], -1, -1) + meta.unsqueeze(1)
        h = torch.cat([cls, x], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        return self.mol_head(h[:, 0]), self.frag_head(h[:, 1:])


def bit_loglik(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Bernoulli log-likelihood of candidate fingerprints under predicted bit logits.
    logits (B, n_bits); bits (B, K, n_bits) in {0,1} -> (B, K)."""
    lp, lq = F.logsigmoid(logits).unsqueeze(1), F.logsigmoid(-logits).unsqueeze(1)
    return (bits * lp + (1 - bits) * lq).sum(-1)

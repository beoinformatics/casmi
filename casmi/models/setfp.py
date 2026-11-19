"""Molecule-level set model: all spectra of one molecule are read jointly (meta/plan_set_model.md).

Per spectrum, peak tokens [fourier(m/z), fourier(precursor - m/z), intensity] get that spectrum's
conditioning (adduct, polarity, instrument, CE, precursor) added and pass ``n_local`` transformer
layers within the spectrum. Then all peak tokens of the molecule's spectra (plus a molecule token)
pass ``n_set`` layers jointly, so a negative-mode peak can attend to the positive-mode spectrum
and a low-energy peak to its high-energy fragments. Two heads on the molecule token:

  emb   L2-normalised embedding, scored against MolEncoder(fingerprint) (InfoNCE, as gpu3/gpu6)
  z     fingerprint-bit logits; f·z is the Bernoulli log-likelihood of a candidate's bits up to a
        candidate-independent constant (BCE + a ranking loss over the hard negatives)

Inference interface matches ContrastiveModel: ``spec(...)`` takes the S spectra of ONE molecule
and returns a (1, D) row; ``mol(bits)`` returns (C, D); the ranker's ``spec @ mol.T`` is the
score of the chosen ``score_mode`` ("emb", "fz" or "sum" = emb + fz_weight · f·z / 100).
fp16-safe (T4/P100).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from casmi.models import featurize as feat
from casmi.models.encoders import EncoderConfig, Fourier, MolEncoder


@dataclass(frozen=True)
class SetConfig:
    d_model: int = 384
    n_local: int = 4
    n_set: int = 2
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.1
    n_fourier: int = 32
    mz_min_period: float = 0.01
    mz_max_period: float = 1000.0
    d_emb: int = 256
    fp_bits: int = 2048
    mol_hidden: int = 1024
    max_peaks: int = 64
    score_mode: str = "emb"  # emb | fz | sum (inference only; can be overridden after loading)
    fz_weight: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _layers(cfg: SetConfig, n: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        cfg.d_model,
        cfg.n_heads,
        cfg.d_ff,
        cfg.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


class SetEncoder(nn.Module):
    def __init__(self, cfg: SetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.fourier = Fourier(cfg.n_fourier, cfg.mz_min_period, cfg.mz_max_period)
        self.peak_in = nn.Sequential(
            nn.Linear(4 * cfg.n_fourier + 1, d), nn.GELU(), nn.Linear(d, d)
        )
        self.adduct = nn.Embedding(len(feat.ADDUCTS), d)
        self.mode = nn.Embedding(len(feat.MODES), d)
        self.instrument = nn.Embedding(len(feat.INSTRUMENTS), d)
        self.ce = nn.Linear(2, d)
        self.prec = nn.Linear(2 * cfg.n_fourier, d)
        self.spec_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.mol_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.local = _layers(cfg, cfg.n_local)
        self.joint = _layers(cfg, cfg.n_set)
        self.norm = nn.LayerNorm(d)
        self.emb = nn.Linear(d, cfg.d_emb)
        self.z = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, cfg.fp_bits))

    def forward(self, peaks, mask, smask, adduct, mode, instrument, ce, precursor_mz):
        """peaks (B, K, P, 2), mask (B, K, P) bool, smask (B, K) bool (spectrum present);
        adduct/mode/instrument (B, K) long, ce/precursor_mz (B, K) float.
        Returns (emb (B, d_emb) L2-normalised, z (B, fp_bits) logits)."""
        b, k, p, _ = peaks.shape
        d = self.cfg.d_model
        mz, it = peaks[..., 0], peaks[..., 1]
        loss = (precursor_mz.unsqueeze(-1) - mz).clamp(min=0)
        x = self.peak_in(torch.cat([self.fourier(mz), self.fourier(loss), it.unsqueeze(-1)], -1))
        known = (ce >= 0).float()
        meta = (
            self.adduct(adduct)
            + self.mode(mode)
            + self.instrument(instrument)
            + self.ce(torch.stack([ce.clamp(min=0) / 100.0, known], -1))
            + self.prec(self.fourier(precursor_mz))
        )  # (B, K, d)
        x = x + meta.unsqueeze(2)
        tok = self.spec_tok.expand(b, k, 1, d) + meta.unsqueeze(2)
        x = torch.cat([tok, x], 2).view(b * k, p + 1, d)
        pad = torch.cat(
            [~smask.unsqueeze(-1), ~(mask & smask.unsqueeze(-1))], -1
        )  # True = ignore; (B, K, P+1)
        # absent spectra: keep their own token visible locally (avoids all-masked rows)
        local_pad = pad.clone()
        local_pad[..., 0] = False
        x = self.local(x, src_key_padding_mask=local_pad.view(b * k, p + 1))
        x = x.view(b, k * (p + 1), d)
        x = torch.cat([self.mol_tok.expand(b, 1, d), x], 1)
        jpad = torch.cat([torch.zeros_like(pad[:, :1, 0]), pad.view(b, -1)], 1)
        x = self.joint(x, src_key_padding_mask=jpad)
        h = self.norm(x[:, 0])
        return F.normalize(self.emb(h), dim=-1), self.z(h)


class SetModel(nn.Module):
    def __init__(self, cfg: SetConfig = SetConfig()):
        super().__init__()
        self.cfg = cfg
        self.enc = SetEncoder(cfg)
        self.molenc = MolEncoder(
            EncoderConfig(
                fp_bits=cfg.fp_bits,
                mol_hidden=cfg.mol_hidden,
                dropout=cfg.dropout,
                d_emb=cfg.d_emb,
            )
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.score_mode, self.fz_weight = cfg.score_mode, cfg.fz_weight

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)

    # ---- inference interface (ContrastiveModel-compatible) --------------------------------
    def spec(self, peaks, mask, adduct, mode, instrument, ce, precursor_mz):
        """The S spectra of ONE molecule: peaks (S, P, 2) ... -> (1, D) score row."""
        one = lambda t: t.unsqueeze(0)  # noqa: E731
        emb, z = self.enc(
            one(peaks),
            one(mask),
            torch.ones_like(one(mask[:, 0])),
            one(adduct),
            one(mode),
            one(instrument),
            one(ce),
            one(precursor_mz),
        )
        return self._row(emb, z.float())

    def mol(self, bits):
        """(C, fp_bits) -> (C, D) columns matching ``spec``."""
        if self.score_mode == "emb":
            return self.molenc(bits)
        if self.score_mode == "fz":
            return bits
        return torch.cat([self.molenc(bits), bits], -1)

    def _row(self, emb, z):
        if self.score_mode == "emb":
            return emb
        if self.score_mode == "fz":
            return z
        return torch.cat([emb, z * (self.fz_weight / 100.0)], -1)


def set_losses(model: SetModel, b: dict, w_bce: float = 1.0, w_fz: float = 1.0) -> dict:
    """b: torch batch with set tensors + pos_fp (B, bits) / neg_fp (B, K, bits) unpacked."""
    emb, z = model.enc(
        b["peaks"],
        b["mask"],
        b["smask"],
        b["adduct"],
        b["mode"],
        b["instrument"],
        b["ce"],
        b["precursor_mz"],
    )
    return two_head_losses(emb, z, model.molenc, model.scale(), b, w_bce, w_fz)


def two_head_losses(emb, z, molenc, scale, b: dict, w_bce: float = 1.0, w_fz: float = 1.0) -> dict:
    """InfoNCE on the embedding + BCE and an f·z ranking loss on the fingerprint logits."""
    from casmi.models.encoders import info_nce

    z = z.float()
    pos = molenc(b["pos_fp"])
    bsz, k, nb = b["neg_fp"].shape
    neg = molenc(b["neg_fp"].view(-1, nb)).view(bsz, k, -1)
    l_emb = info_nce(emb, pos, neg, scale)
    l_bce = F.binary_cross_entropy_with_logits(z, b["pos_fp"])
    # ranking on f·z: positive vs its own hard negatives (bits only differ where structures do)
    fz_pos = (z * b["pos_fp"]).sum(-1, keepdim=True)
    fz_neg = torch.einsum("bn,bkn->bk", z, b["neg_fp"])
    logits = torch.cat([fz_pos, fz_neg], 1)
    l_fz = F.cross_entropy(logits, torch.zeros(bsz, dtype=torch.long, device=z.device))
    loss = l_emb + w_bce * l_bce + w_fz * l_fz
    return {
        "loss": loss,
        "emb": l_emb,
        "bce": l_bce,
        "fz": l_fz,
        "e": emb,
        "z": z,
        "pos": pos,
        "neg": neg,
    }


def merged_losses(model, b: dict, w_bce: float = 1.0, w_fz: float = 1.0) -> dict:
    """Merged-spectrum model with ``z_head`` (casmi/models/merged.py)."""
    emb, z = model.heads_batch(b)
    return two_head_losses(emb, z, model.mol, model.scale(), b, w_bce, w_fz)

"""Frozen DreaMS + small adapter: spectrum -> molecule embedding (user-approved, 2026-11-19).

DreaMS (casmi/models/dreams.py, pretrained on public GeMS spectra, frozen) summarises every
spectrum as [precursor-token state, mean of peak-token states] (2 x 1024). The adapter projects
each summary, adds that spectrum's conditioning (adduct, polarity, instrument, energy, precursor)
and reads all of a molecule's spectra jointly with a few transformer layers over the spectrum
tokens (+ a molecule token); the molecule token is mapped into the MolEncoder space and trained
with InfoNCE against the 64 mass-window hard negatives, as gpu6 / the merged model.

Training uses a cache of the frozen summaries (``embed_rows``: one pass of DreaMS over the
training index); inference runs DreaMS on the query spectra (``spec``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.models import featurize as feat
from casmi.models.dreams import D_MODEL, DreamsBackbone, to_input
from casmi.models.encoders import EncoderConfig, Fourier, MolEncoder

D_SUMMARY = 2 * D_MODEL


@dataclass(frozen=True)
class AdapterConfig:
    d_model: int = 512
    n_layers: int = 2
    n_heads: int = 8
    dropout: float = 0.1
    d_emb: int = 256
    fp_bits: int = 2048
    mol_hidden: int = 1024
    n_fourier: int = 32
    n_peaks: int = 100  # DreaMS input peaks
    finetune_layers: int = 0  # > 0: the last k backbone layers train (backbone saved in model.pt)
    dreams_ckpt: str = "data/external/dreams/ssl_model.ckpt"

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def embed_rows(backbone, spectra, precs, device, batch: int = 0, n_peaks: int = 100):
    """Frozen DreaMS summaries (N, 2048) float16 for a list of library spectra. The first
    layer expands every peak to ~12k Fourier features: batch 256 on a GPU, 32 on CPU."""
    batch = batch or (256 if device.type == "cuda" else 32)
    out = np.zeros((len(spectra), D_SUMMARY), np.float16)
    for s in range(0, len(spectra), batch):
        x = torch.from_numpy(to_input(spectra[s : s + batch], precs[s : s + batch], n_peaks))
        x = x.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            h = summarise(backbone(x).float(), x)
        out[s : s + batch] = h.cpu().numpy().astype(np.float16)
    return out


def summarise(h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Token states (M, n, 1024) of inputs x (M, n, 2) -> [precursor token, mean peak token]."""
    real = (x[..., 0] > 0).float()
    real[:, 0] = 0
    mean = (h * real.unsqueeze(-1)).sum(1) / real.sum(1, keepdim=True).clamp(min=1)
    return torch.cat([h[:, 0], mean], -1)


class Adapter(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.inp = nn.Sequential(nn.LayerNorm(D_SUMMARY), nn.Linear(D_SUMMARY, d), nn.GELU())
        self.adduct = nn.Embedding(len(feat.ADDUCTS), d)
        self.mode = nn.Embedding(len(feat.MODES), d)
        self.instrument = nn.Embedding(len(feat.INSTRUMENTS), d)
        self.ce = nn.Linear(2, d)
        self.fourier = Fourier(cfg.n_fourier, 0.01, 1000.0)
        self.prec = nn.Linear(2 * cfg.n_fourier, d)
        self.mol_tok = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, 4 * d, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.d_emb)

    def forward(self, emb, smask, adduct, mode, instrument, ce, precursor_mz):
        """emb (B, K, 2048), smask (B, K) bool, meta (B, K) -> (B, d_emb) L2-normalised."""
        known = (ce >= 0).float()
        x = (
            self.inp(emb.float())
            + self.adduct(adduct)
            + self.mode(mode)
            + self.instrument(instrument)
            + self.ce(torch.stack([ce.clamp(min=0) / 100.0, known], -1))
            + self.prec(self.fourier(precursor_mz))
        )
        b = x.shape[0]
        x = torch.cat([self.mol_tok.expand(b, -1, -1), x], 1)
        pad = torch.cat([torch.zeros_like(smask[:, :1]), ~smask], 1)
        x = self.encoder(x, src_key_padding_mask=pad)
        return F.normalize(self.out(self.norm(x[:, 0])), dim=-1)


class DreamsAdapterModel(nn.Module):
    """Adapter + MolEncoder; the frozen backbone is attached for inference only
    (``attach_backbone``), so checkpoints hold the adapter alone."""

    def __init__(self, cfg: AdapterConfig = AdapterConfig()):
        super().__init__()
        self.cfg = cfg
        self.adapter = Adapter(cfg)
        self.mol = MolEncoder(
            EncoderConfig(
                fp_bits=cfg.fp_bits, mol_hidden=cfg.mol_hidden, dropout=cfg.dropout, d_emb=cfg.d_emb
            )
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.backbone = None
        if cfg.finetune_layers:  # a submodule: trained and saved
            self.ft = DreamsBackbone()
            self.ft.freeze_below(cfg.finetune_layers)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)

    def attach_backbone(self, backbone) -> None:
        object.__setattr__(self, "backbone", backbone.eval())  # not a submodule: not saved

    def _bb(self):
        return self.ft if self.cfg.finetune_layers else self.backbone

    def encode_batch(self, b: dict) -> torch.Tensor:
        """Cached summaries (b["emb"]) or, for fine-tuning, DreaMS inputs b["dspec"]
        (B, K, 1 + n, 2) run through the backbone here."""
        emb = b.get("emb")
        if emb is None:
            x = b["dspec"][b["smask"]]
            h = summarise(self.ft(x), x)
            emb = h.new_zeros(*b["smask"].shape, h.shape[-1])
            emb[b["smask"]] = h.to(emb.dtype)
        return self.adapter(
            emb,
            b["smask"],
            b["adduct"],
            b["mode"],
            b["instrument"],
            b["ce"],
            b["precursor_mz"],
        )

    def spec(self, peaks, mask, adduct, mode, instrument, ce, precursor_mz):
        """The S spectra of ONE molecule (ranker interface; peaks as the library stores them)
        -> (1, d_emb)."""
        bb = self._bb()
        if bb is None:
            raise RuntimeError("attach_backbone() first")
        pk, mk = peaks.cpu().numpy(), mask.cpu().numpy()
        spectra = [(pk[i, mk[i], 0], pk[i, mk[i], 1]) for i in range(len(pk))]
        dev = peaks.device
        bb.to(dev)
        e = embed_rows(bb, spectra, precursor_mz.cpu().numpy(), dev, n_peaks=self.cfg.n_peaks)
        e = torch.from_numpy(e).to(dev)[None]
        one = lambda t: t[None]  # noqa: E731
        return self.adapter(
            e,
            torch.ones(1, len(spectra), dtype=torch.bool, device=dev),
            one(adduct),
            one(mode),
            one(instrument),
            one(ce),
            one(precursor_mz),
        )

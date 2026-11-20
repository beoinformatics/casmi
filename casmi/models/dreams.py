"""DreaMS spectrum backbone (frozen or fine-tuned) for our spectrum -> molecule models.

Our own re-implementation of the architecture of
  Bushuiev R. et al., "Self-supervised learning of molecular representations from millions of
  tandem mass spectra using DreaMS", Nature Biotechnology (2025).
  Code github.com/pluskal-lab/DreaMS (MIT, Copyright (c) 2024 Roman Bushuiev); pretrained weights
  ``ssl_model.ckpt`` from huggingface.co/roman-bushuiev/DreaMS (MIT), pretrained on GeMS
  (public MassIVE spectra) only.
Written from the MIT source (dreams/models/dreams/{dreams,layers}.py, layers/fourier_features.py);
no DreaMS / Lightning import is needed: the Lightning checkpoint is read with a stub unpickler and
only its state_dict is used.

Input (as in pretraining, DataFormatA): S (B, 1 + n, 2) with token 0 = precursor (m/z, 1.1) and
tokens 1..n = the top-n peaks by intensity (raw m/z in Da, intensity relative to the base peak,
NOT sqrt-transformed); m/z == 0 marks padding; a masked peak (SSL) has m/z = -1.

Architecture: token = [ReLU(Linear(2, 44)(m/z / 1000, I)), ff_fourier(fourier(m/z))] (44 + 980);
fourier = cos/sin of 2*pi*m/z*b with b = 1/(1e-4 k), k = 2, 4, ..., 9998 and 1/k, k = 2..999
(5997 frequencies); ff_fourier = 5 Linear layers (11994 -> 512 x 4 -> 980), ReLU after each.
7 pre-LayerNorm layers, 8 heads, no q/k/v/o or FFN biases, ReLU FFN 4096, final LayerNorm.
Attention bias (non-parametrised "graphormer" m/z differences): sum_d (F_id - F_jd) = s_i - s_j
with F the ff_fourier output. Padding masks the QUERY rows of padded tokens (they attend
uniformly), not the keys: real tokens see padded tokens, exactly as the original.
Precision: the Fourier projection needs fp32 (m/z * b reaches ~5e6 cycles).
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MAX_MZ = 1000.0
X_MIN = 1e-4
PREC_INTENS = 1.1
D_PEAK, D_FOURIER = 44, 980
D_MODEL = D_PEAK + D_FOURIER
N_LAYERS, N_HEADS = 7, 8
HOT_BIN = 0.05
N_HOT = int(round(MAX_MZ / HOT_BIN))


def fourier_freqs() -> torch.Tensor:
    b = [1.0 / (X_MIN * i) for i in range(2, math.ceil(1 / X_MIN), 2)]
    b += [1.0 / i for i in range(2, math.ceil(MAX_MZ))]
    return torch.tensor(b, dtype=torch.float32)[None]  # (1, 5997)


class DreamsBackbone(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.register_buffer("freqs", fourier_freqs(), persistent=False)
        nf = 2 * self.freqs.shape[1]
        self.ff_peak = nn.Linear(2, D_PEAK)
        dims = [nf, 512, 512, 512, 512, D_FOURIER]
        self.ff_fourier = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(dims, dims[1:], strict=False)
        )
        self.att_w = nn.ParameterList(
            nn.Parameter(torch.empty(4 * D_MODEL, D_MODEL)) for _ in range(N_LAYERS)
        )
        self.ff_in = nn.ModuleList(
            nn.Linear(D_MODEL, 4 * D_MODEL, bias=False) for _ in range(N_LAYERS)
        )
        self.ff_out = nn.ModuleList(
            nn.Linear(4 * D_MODEL, D_MODEL, bias=False) for _ in range(N_LAYERS)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(D_MODEL) for _ in range(2 * N_LAYERS + 1))
        self.dropout = dropout
        self.hot = None  # optional SSL head Linear(1024, 20000), for checks only

    def _fourier(self, mz: torch.Tensor) -> torch.Tensor:
        with torch.autocast(mz.device.type, enabled=False):
            x = 2 * math.pi * mz.float().unsqueeze(-1) @ self.freqs
            x = torch.cat([torch.cos(x), torch.sin(x)], -1)
            for i, lin in enumerate(self.ff_fourier):
                x = F.relu(lin(x))
                if i < len(self.ff_fourier) - 1:
                    x = F.dropout(x, self.dropout, self.training)
            return x

    def freeze_below(self, n_train: int) -> None:
        """Fine-tuning: only the last ``n_train`` layers and the final LayerNorm train."""
        self.n_train = n_train
        for p in self.parameters():
            p.requires_grad_(False)
        for i in range(N_LAYERS - n_train, N_LAYERS):
            mods = [self.ff_in[i], self.ff_out[i], self.norms[2 * i], self.norms[2 * i + 1]]
            self.att_w[i].requires_grad_(True)
            for m in mods:
                m.requires_grad_(True)
        self.norms[-1].requires_grad_(True)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """spec (B, n, 2) -> token states (B, n, 1024); token 0 is the precursor. After
        ``freeze_below(k)`` the frozen part runs without autograd (no activations kept)."""
        first = N_LAYERS - getattr(self, "n_train", N_LAYERS)
        with torch.set_grad_enabled(torch.is_grad_enabled() and first == 0):
            x, bias, qmask = self._embed(spec)
            for i in range(first):
                x = self._layer(i, x, bias, qmask)
        for i in range(first, N_LAYERS):
            x = self._layer(i, x, bias, qmask)
        return self.norms[-1](x)

    def _embed(self, spec: torch.Tensor):
        pad = spec[..., 0] == 0
        pe = F.relu(self.ff_peak(spec / spec.new_tensor([MAX_MZ, 1.0])))
        ff = self._fourier(spec[..., 0])
        x = torch.cat([pe.to(ff.dtype), ff], -1)
        s = ff.sum(-1)
        bias = (s[:, :, None] - s[:, None, :]).unsqueeze(1)  # (B, 1, n, n): s_i - s_j
        qmask = pad[:, None, :, None]
        return F.dropout(x, self.dropout, self.training), bias, qmask

    def _layer(self, i: int, x, bias, qmask):
        b, n, _ = x.shape
        hd = D_MODEL // N_HEADS
        h = self.norms[2 * i](x)
        w = self.att_w[i]
        q, k, v = F.linear(h, w[: 3 * D_MODEL]).chunk(3, -1)
        q, k, v = (t.reshape(b, n, N_HEADS, hd).transpose(1, 2) for t in (q, k, v))
        with torch.autocast(x.device.type, enabled=False):
            a = (q.float() @ k.float().transpose(-2, -1)) * hd**-0.5 + bias
            a = a.masked_fill(qmask, -1e9).softmax(-1)
            a = F.dropout(a, self.dropout, self.training)
            o = (a @ v.float()).transpose(1, 2).reshape(b, n, D_MODEL)
        o = F.linear(o.to(h.dtype), w[3 * D_MODEL :])
        x = x + F.dropout(o, self.dropout, self.training)
        h = self.norms[2 * i + 1](x)
        h = self.ff_out[i](F.dropout(F.relu(self.ff_in[i](h)), self.dropout, self.training))
        x = x + F.dropout(h, self.dropout, self.training)
        return x


# ---- checkpoint --------------------------------------------------------------------------------
class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__["state"] = st


class _Unpickler(pickle.Unpickler):
    _STUB = ("dreams", "msml", "pytorch_lightning", "lightning_fabric", "lightning")

    def find_class(self, mod, name):
        if mod.split(".")[0] in self._STUB:
            return type(name, (_Stub,), {})
        return super().find_class(mod, name)


class _PickleModule:
    __name__ = "casmi_stub_pickle"
    Unpickler = _Unpickler

    @staticmethod
    def load(f, **kw):
        return _Unpickler(f, **kw).load()


def load_state(path: str | Path) -> dict:
    ck = torch.load(path, map_location="cpu", pickle_module=_PickleModule, weights_only=False)
    return ck["state_dict"]


def load_backbone(path: str | Path, dropout: float = 0.0, with_hot: bool = False) -> DreamsBackbone:
    """DreaMS ssl_model.ckpt -> DreamsBackbone (state-dict names mapped; strict)."""
    sd = load_state(path)
    m = DreamsBackbone(dropout)
    new = {"ff_peak.weight": sd["ff_peak.ff.0.weight"], "ff_peak.bias": sd["ff_peak.ff.0.bias"]}
    for i, j in enumerate((0, 3, 6, 9, 12)):
        new[f"ff_fourier.{i}.weight"] = sd[f"ff_fourier.ff.{j}.weight"]
        new[f"ff_fourier.{i}.bias"] = sd[f"ff_fourier.ff.{j}.bias"]
    for i in range(N_LAYERS):
        new[f"att_w.{i}"] = sd[f"transformer_encoder.atts.{i}.weights"]
        new[f"ff_in.{i}.weight"] = sd[f"transformer_encoder.ffs.{i}.in_proj.weight"]
        new[f"ff_out.{i}.weight"] = sd[f"transformer_encoder.ffs.{i}.out_proj.weight"]
    for i in range(2 * N_LAYERS + 1):
        new[f"norms.{i}.weight"] = sd[f"transformer_encoder.scales.{i}.weight"]
        new[f"norms.{i}.bias"] = sd[f"transformer_encoder.scales.{i}.bias"]
    # the checkpoint's frequencies must be ours (fixed, not trained)
    assert torch.allclose(sd["fourier_enc.b"].float(), m.freqs, rtol=1e-6)
    m.load_state_dict(new, strict=True)
    if with_hot:
        m.hot = nn.Linear(D_MODEL, N_HOT)
        m.hot.load_state_dict({"weight": sd["ff_out.ff.0.weight"], "bias": sd["ff_out.ff.0.bias"]})
    return m


# ---- input -------------------------------------------------------------------------------------
def to_input(spectra, precs, n_peaks: int = 100, sqrt_intensity: bool = True) -> np.ndarray:
    """spectra: list of (mz, it) as stored in our library (sqrt-transformed intensities if
    ``sqrt_intensity``) -> (B, 1 + n_peaks, 2) float32 in DreaMS format."""
    out = np.zeros((len(spectra), 1 + n_peaks, 2), np.float32)
    for i, ((mz, it), p) in enumerate(zip(spectra, precs, strict=True)):
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        if sqrt_intensity:
            it = it**2
        keep = (mz > 0) & (it > 0)
        mz, it = mz[keep], it[keep]
        if len(mz) > n_peaks:
            o = np.argsort(-it, kind="stable")[:n_peaks]
            mz, it = mz[o], it[o]
        o = np.argsort(mz)
        mz, it = mz[o], it[o]
        out[i, 0] = (p, PREC_INTENS)
        if len(mz):
            out[i, 1 : 1 + len(mz), 0] = mz
            out[i, 1 : 1 + len(mz), 1] = it / it.max()
    return out

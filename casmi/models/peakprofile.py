"""Peak-family network: a piece's H-shift profile from its structure (the peak-isomer sub-challenge,
scripts/peak_profile_model.py), and its optional use inside the physics scorer.

Input per (piece, spectrum context): log1p Morgan count fingerprint of the piece string
(casmi.fragtable.identities: heavy atoms with their parent H counts, so cut atoms show) + depth,
polarity, energy group, size. Output: softmax over the 7 H shifts k = -3..3, the share of the
piece's ion intensity at each shift.

``ProfileModel`` serves the physics scorer: profiles for selected fragment rows of a
casmi.physics.FragTable, cached by (identity, polarity, energy group, depth).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch import nn

RDLogger.DisableLog("rdApp.*")
NBITS = 512
N_CONTEXT = 7
X_HIGH = 15.0  # meV per mode: energy groups unknown / below / at or above


def energy_group(x: float) -> int:
    """0 unknown, 1 below X_HIGH, 2 at or above (as scripts/peak_isomer_bench.egroup)."""
    if not np.isfinite(x):
        return 0
    return 1 if x < X_HIGH else 2


def piece_fps(idents: list[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(idents), NBITS), np.float32)
    for i, s in enumerate(idents):
        m = Chem.MolFromSmiles(s, sanitize=False)
        if m is None:
            continue
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
        out[i] = gen.GetCountFingerprintAsNumPy(m)
    return np.log1p(out)


def context(depth, pol, eg, heavy) -> np.ndarray:
    depth, pol, eg = np.asarray(depth), np.asarray(pol), np.asarray(eg, int)
    c = np.zeros((len(depth), N_CONTEXT), np.float32)
    c[:, 0] = depth == 1
    c[:, 1] = depth >= 2
    c[:, 2] = pol == "+"
    c[np.arange(len(eg)), 3 + eg] = 1
    c[:, 6] = np.asarray(heavy) / 30.0
    return c


class Net(nn.Module):
    def __init__(self, d_in: int = NBITS + N_CONTEXT, h: int = 256):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d_in, h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, 7),
        )

    def forward(self, x):
        return self.f(x)


class ProfileModel:
    """Loaded network + caches; ``profiles`` returns (n, 7) shift shares for fragment rows."""

    def __init__(self, path: str, cache_size: int = 200_000):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("nbits", NBITS) != NBITS:
            raise ValueError(f"profile model {path}: nbits {ck.get('nbits')} != {NBITS}")
        self.net = Net(NBITS + N_CONTEXT, ck.get("hidden", 256))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self._fp: OrderedDict = OrderedDict()
        self._prof: OrderedDict = OrderedDict()
        self.cache_size = cache_size

    def _fingerprint(self, ident: str) -> np.ndarray:
        if ident not in self._fp:
            self._fp[ident] = piece_fps([ident])[0]
            if len(self._fp) > self.cache_size:
                self._fp.popitem(last=False)
        return self._fp[ident]

    def profiles(self, idents, depth, heavy, positive: bool, eg: int) -> np.ndarray:
        pol = "+" if positive else "-"
        keys = [(s, pol, eg, int(d)) for s, d in zip(idents, depth, strict=True)]
        todo = [i for i, k in enumerate(keys) if k not in self._prof]
        if todo:
            fp = np.stack([self._fingerprint(idents[i]) for i in todo])
            ctx = context(
                [depth[i] for i in todo],
                [pol] * len(todo),
                [eg] * len(todo),
                [heavy[i] for i in todo],
            )
            with torch.no_grad():
                p = torch.softmax(self.net(torch.from_numpy(np.concatenate([fp, ctx], 1))), -1)
            for i, row in zip(todo, p.numpy().astype(float), strict=True):
                self._prof[keys[i]] = row
        out = np.stack([self._prof[k] for k in keys])  # before eviction: all keys present
        for k in keys:
            self._prof.move_to_end(k)
        while len(self._prof) > self.cache_size:
            self._prof.popitem(last=False)
        return out

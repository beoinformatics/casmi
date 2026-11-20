"""Pairwise "who keeps the charge" model (meta/ideas_plan.md, track 4 step 1).

Given the two complementary fragments of a depth-1 cleavage, the ion mode, the bond order and the
collision energy, predict P(fragment A carries the charge). Antisymmetric by construction:
logit(A, B) = g(A, B) - g(B, A), so P(A) + P(B) = 1. Fragments are Morgan fingerprints of the
fragment SMILES (casmi.models.featurize.fingerprint); the chemistry that decides is local to the
cut (amines, amides, carbonyls, aromatic systems), so the model transfers across scaffolds.
Trained by scripts/train_proton.py on labels from scripts/build_proton_labels.py.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

N_CTX = 6  # positive, negative, order 1, order 2, order 3, log1p(ce) (0 if unknown)


@dataclass(frozen=True)
class ProtonConfig:
    n_bits: int = 1024
    radius: int = 2
    hidden: int = 256
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def context(mode: str, bond_order: float, ce: float) -> np.ndarray:
    c = np.zeros(N_CTX, np.float32)
    c[0 if mode == "positive" else 1] = 1.0
    c[2 + min(max(int(round(bond_order)), 1), 3) - 1] = 1.0
    c[5] = np.log1p(max(float(ce), 0.0)) if ce is not None and ce >= 0 else 0.0
    return c


def frag_fingerprint(smiles: str, n_bits: int, radius: int = 2) -> np.ndarray:
    """Unpacked Morgan bits of a fragment SMILES (from Chem.MolFragmentToSmiles). Fragments cut
    out of aromatic rings may not sanitise; then aromaticity perception is skipped rather than
    the fragment dropped. Zeros if nothing parses."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None and isinstance(smiles, str):
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            try:
                mol.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(
                    mol,
                    sanitizeOps=Chem.SANITIZE_ALL
                    ^ Chem.SANITIZE_KEKULIZE
                    ^ Chem.SANITIZE_SETAROMATICITY
                    ^ Chem.SANITIZE_PROPERTIES,
                )
            except Exception:
                mol = None
    out = np.zeros(n_bits, np.uint8)
    if mol is None:
        return out
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    try:
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), out)
    except Exception:
        pass
    return out


class ProtonModel(nn.Module):
    def __init__(self, cfg: ProtonConfig = ProtonConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.n_bits
        self.g = nn.Sequential(
            nn.Linear(2 * d + N_CTX, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """logit that A keeps the charge; antisymmetric in (A, B)."""
        ab = self.g(torch.cat([fa, fb, ctx], dim=1))
        ba = self.g(torch.cat([fb, fa, ctx], dim=1))
        return (ab - ba).squeeze(1)


class ProtonScorer:
    """Inference wrapper: P(fragment A keeps the charge) for SMILES pairs, with caching."""

    def __init__(self, path: str, device: str = "cpu", fp_cache: int = 200_000):
        """``fp_cache``: fragment fingerprints kept (n_bits float32 each: 200k x 1024 = 0.8 GB;
        use a few thousand in multi-process or memory-tight runs)."""
        cfg = json.loads((Path(path) / "config.json").read_text())["model"]
        self.cfg = ProtonConfig(**cfg)
        self.model = ProtonModel(self.cfg)
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location=device))
        self.model.eval()
        self.device = device
        self._fp = lru_cache(maxsize=fp_cache)(self._fp_uncached)  # bounded per scorer

    def _fp_uncached(self, smiles: str) -> np.ndarray:
        return frag_fingerprint(smiles, self.cfg.n_bits, self.cfg.radius).astype(np.float32)

    @torch.no_grad()
    def prob(self, pairs: list[tuple[str, str]], mode: str, bond_orders, ces) -> np.ndarray:
        if not pairs:
            return np.zeros(0)
        fa = torch.from_numpy(np.stack([self._fp(a) for a, _ in pairs]))
        fb = torch.from_numpy(np.stack([self._fp(b) for _, b in pairs]))
        ctx = torch.from_numpy(
            np.stack([context(mode, o, c) for o, c in zip(bond_orders, ces, strict=True)])
        )
        logit = self.model(fa.to(self.device), fb.to(self.device), ctx.to(self.device))
        return torch.sigmoid(logit).cpu().numpy()


class CleavageProbModel(nn.Module):
    """Second factor of the factorised forward model: does this depth-1 cleavage show up at this
    collision energy, and how strongly? Symmetric in the two halves: h(A, B) + h(B, A). Two
    outputs: logit P(observed) and predicted log1p(relative intensity of the stronger side)."""

    def __init__(self, cfg: ProtonConfig = ProtonConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.n_bits
        self.h = nn.Sequential(
            nn.Linear(2 * d + N_CTX, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 2),
        )

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """(N, 2): [logit observed, log1p intensity]; symmetric in (A, B)."""
        return self.h(torch.cat([fa, fb, ctx], dim=1)) + self.h(torch.cat([fb, fa, ctx], dim=1))


class CleavageProbScorer:
    """Inference wrapper for CleavageProbModel over fragment SMILES pairs."""

    def __init__(self, path: str, device: str = "cpu", fp_cache: int = 200_000):
        """``fp_cache``: fragment fingerprints kept (n_bits float32 each: 200k x 1024 = 0.8 GB;
        use a few thousand in multi-process or memory-tight runs)."""
        cfg = json.loads((Path(path) / "config.json").read_text())["model"]
        self.cfg = ProtonConfig(**cfg)
        self.model = CleavageProbModel(self.cfg)
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location=device))
        self.model.eval()
        self.device = device
        self._fp = lru_cache(maxsize=200_000)(self._fp_uncached)

    def _fp_uncached(self, smiles: str) -> np.ndarray:
        return frag_fingerprint(smiles, self.cfg.n_bits, self.cfg.radius).astype(np.float32)

    @torch.no_grad()
    def predict(self, pairs: list[tuple[str, str]], mode: str, bond_orders, ces):
        """(P(observed), predicted relative intensity) per pair."""
        if not pairs:
            return np.zeros(0), np.zeros(0)
        fa = torch.from_numpy(np.stack([self._fp(a) for a, _ in pairs]))
        fb = torch.from_numpy(np.stack([self._fp(b) for _, b in pairs]))
        ctx = torch.from_numpy(
            np.stack([context(mode, o, c) for o, c in zip(bond_orders, ces, strict=True)])
        )
        out = self.model(fa.to(self.device), fb.to(self.device), ctx.to(self.device)).cpu().numpy()
        return 1 / (1 + np.exp(-out[:, 0])), np.expm1(np.maximum(out[:, 1], 0.0))


class ProtonAdditiveModel(nn.Module):
    """Additive variant: logit(A keeps the charge) = f(A, ctx) - f(B, ctx), with f a learned
    per-fragment "gas-phase basicity". If it matches the pairwise model, charge retention is an
    absolute per-fragment property (the kinetic method at scale) and f can be compared with
    quantum-chemical proton affinities; if it falls short, the context terms matter."""

    def __init__(self, cfg: ProtonConfig = ProtonConfig()):
        super().__init__()
        self.cfg = cfg
        self.f = nn.Sequential(
            nn.Linear(cfg.n_bits + N_CTX, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )

    def basicity(self, fp: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.f(torch.cat([fp, ctx], dim=1)).squeeze(1)

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.basicity(fa, ctx) - self.basicity(fb, ctx)


class LabilityModel(nn.Module):
    """Parametric cleavage model (quasi-equilibrium cartoon): a bond's barrier is additive in its
    two halves, E0 = e(A) + e(B), the collision energy sets an effective temperature, and

        logit P(observed) = beta(ce, mode) * (mu(ce, mode) - E0)

    so channels compete like a Boltzmann weighting over barriers. Second output: predicted
    log1p intensity = gamma(ce, mode) * (mu - E0) + delta(ce, mode). If this matches the free
    CleavageProbModel, bond lability is a per-bond scale (like basicity per fragment) and spectra
    can be transported across collision energies."""

    def __init__(self, cfg: ProtonConfig = ProtonConfig()):
        super().__init__()
        self.cfg = cfg
        self.e = nn.Sequential(
            nn.Linear(cfg.n_bits, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Linear(cfg.hidden, 1),
        )
        # temperature-like scalars from the context (mode, bond order, log CE)
        self.t = nn.Sequential(nn.Linear(N_CTX, 32), nn.ReLU(), nn.Linear(32, 4))

    def barrier(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        return (self.e(fa) + self.e(fb)).squeeze(1)

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        e0 = self.barrier(fa, fb)
        t = self.t(ctx)
        beta, mu, gamma, delta = (
            torch.nn.functional.softplus(t[:, 0]) + 1e-3,
            t[:, 1],
            torch.nn.functional.softplus(t[:, 2]),
            t[:, 3],
        )
        return torch.stack([beta * (mu - e0), gamma * (mu - e0) + delta], dim=1)


class CoupledLabilityModel(nn.Module):
    """LabilityModel with charge direction: the barrier of a bond depends on where the proton
    sits, so E0 = e(A) + e(B) + c(|f(A) - f(B)|, f(A) + f(B)), with f a frozen basicity network
    (ProtonAdditiveModel) and c a small learned function. Energy transport as in LabilityModel."""

    def __init__(self, basicity: nn.Module, cfg: ProtonConfig = ProtonConfig()):
        super().__init__()
        self.cfg = cfg
        self.basicity = basicity
        for p in self.basicity.parameters():
            p.requires_grad_(False)
        self.e = nn.Sequential(
            nn.Linear(cfg.n_bits, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Linear(cfg.hidden, 1),
        )
        self.c = nn.Sequential(nn.Linear(2 + N_CTX, 32), nn.ReLU(), nn.Linear(32, 1))
        self.t = nn.Sequential(nn.Linear(N_CTX, 32), nn.ReLU(), nn.Linear(32, 4))

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            ba, bb = self.basicity.basicity(fa, ctx), self.basicity.basicity(fb, ctx)
        # bounded coupling inputs: the basicity logits can be large, and an unbounded barrier
        # term drove the temperature factor to zero (constant-0.5 collapse, 2026-11-17)
        coupling = torch.tanh(torch.stack([(ba - bb).abs(), ba + bb], dim=1) / 5.0)
        e0 = (self.e(fa) + self.e(fb)).squeeze(1) + self.c(torch.cat([coupling, ctx], 1)).squeeze(1)
        t = self.t(ctx)
        beta = torch.nn.functional.softplus(t[:, 0] + 0.5) + 0.05  # starts near 1
        gamma = torch.nn.functional.softplus(t[:, 2] + 0.5)
        return torch.stack([beta * (t[:, 1] - e0), gamma * (t[:, 1] - e0) + t[:, 3]], dim=1)

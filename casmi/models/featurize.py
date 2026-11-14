"""Featurisation for the learned ranker: spectra -> fixed-size arrays; SMILES -> fingerprints.

Spectra are expected *after* `io.preprocess` (m/z-sorted, transformed intensity, max = 1).
Everything here is numpy-only (no torch), so it can run in data-prep workers and on Kaggle.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from casmi import chem

ADDUCTS = (*chem.TEST_ADDUCTS, "other")
ADDUCT_INDEX = {a: i for i, a in enumerate(ADDUCTS)}
MODES = ("positive", "negative")
INSTRUMENTS = ("timstof", "qtof", "orbitrap", "iontrap", "qqq", "other")

# Order matters: first match wins.
_INSTRUMENT_RULES = [
    ("timstof", r"timstof"),
    ("orbitrap", r"orbitrap|q-?exactive|qft|itft|qehf|hybrid ?ft|\bft\b|-ft$|hrms-ft|qit-ft|ltq"),
    ("qtof", r"q-?tof|qtof|maxis|impact|synapt|\btof\b|^tof$|ittof|esi-tof|lc-esi-tof|tof/ms"),
    ("qqq", r"qqq|qq\b|quattro|-qq$"),
    ("iontrap", r"ion ?trap|iontrap|\bqit\b|\blit\b|-it$|-qit$"),
]


def instrument_family(name) -> str:
    if not isinstance(name, str) or not name.strip():
        return "other"
    s = name.strip().lower()
    for fam, pat in _INSTRUMENT_RULES:
        if re.search(pat, s):
            return fam
    return "other"


@dataclass(frozen=True)
class SpectrumFeatConfig:
    max_peaks: int = 64  # keep the most intense peaks (input is already top-N filtered)

    def to_dict(self) -> dict:
        return asdict(self)


def spectrum_features(
    mz,
    intensity,
    precursor_mz: float,
    adduct: str,
    mode: str,
    collision_energy,
    instrument,
    cfg: SpectrumFeatConfig = SpectrumFeatConfig(),
):
    """Returns dict: peaks (max_peaks, 2) float32 [m/z, intensity], mask (max_peaks,) bool,
    adduct, mode, instrument (int), ce (float32; -1 if unknown), precursor_mz, neutral_mass."""
    mz = np.asarray(mz, np.float32)
    it = np.asarray(intensity, np.float32)
    if len(mz) > cfg.max_peaks:
        keep = np.sort(np.argpartition(-it, cfg.max_peaks - 1)[: cfg.max_peaks])
        mz, it = mz[keep], it[keep]
    peaks = np.zeros((cfg.max_peaks, 2), np.float32)
    mask = np.zeros(cfg.max_peaks, bool)
    peaks[: len(mz), 0], peaks[: len(mz), 1], mask[: len(mz)] = mz, it, True
    ce = np.asarray(collision_energy if collision_energy is not None else [], np.float32)
    ce = float(np.nanmean(ce)) if ce.size and np.isfinite(ce).any() else -1.0
    try:
        nm = chem.neutral_mass(float(precursor_mz), adduct)
    except ValueError:
        nm = float("nan")
    return {
        "peaks": peaks,
        "mask": mask,
        "adduct": ADDUCT_INDEX.get(adduct, ADDUCT_INDEX["other"]),
        "mode": MODES.index(mode) if mode in MODES else 0,
        "instrument": INSTRUMENTS.index(instrument_family(instrument)),
        "ce": np.float32(ce),
        "precursor_mz": np.float32(precursor_mz),
        "neutral_mass": np.float32(nm),
    }


@dataclass(frozen=True)
class FingerprintConfig:
    radius: int = 2
    n_bits: int = 2048

    def to_dict(self) -> dict:
        return asdict(self)


_GEN: dict = {}


def fingerprint(smiles: str, cfg: FingerprintConfig = FingerprintConfig()) -> np.ndarray | None:
    """Morgan bit vector as packed uint8 (n_bits/8 bytes); None if unparsable.
    Stereo is ignored (the metric ignores it too)."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    key = (cfg.radius, cfg.n_bits)
    gen = _GEN.get(key)
    if gen is None:
        gen = _GEN[key] = rdFingerprintGenerator.GetMorganGenerator(
            radius=cfg.radius, fpSize=cfg.n_bits, includeChirality=False
        )
    fp = gen.GetFingerprint(mol)
    arr = np.zeros(cfg.n_bits, np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return np.packbits(arr)


def unpack(fp_packed: np.ndarray, n_bits: int = 2048) -> np.ndarray:
    """(..., n_bits/8) uint8 -> (..., n_bits) float32 in {0, 1}."""
    return np.unpackbits(fp_packed, axis=-1)[..., :n_bits].astype(np.float32)

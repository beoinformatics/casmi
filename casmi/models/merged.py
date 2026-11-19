"""Merged-spectrum model: all spectra of one molecule become ONE consensus peak list whose peaks
carry how they behave across the spectra (user idea, 2026-11-19).

Peaks of the same polarity within max(tol_ppm, tol_da) are one ion. Per merged peak:

    mz         intensity-weighted mean m/z
    max_it     max intensity over the spectra of its polarity (spectra are max-normalised)
    mean_it    mean intensity (absent = 0)
    freq       share of the polarity's spectra that contain it (reproducible ion vs noise)
    spread     m/z spread across spectra, ppm / 10 (real ions agree; noise / interference wanders)
    ce_peak    energy where it is strongest, eV / 100 (appearance: labile vs deep fragments)
    ce_known   1 if the polarity's spectra have >= 2 distinct known energies
    slope      rank correlation of intensity with energy (grows / fades: the breakdown curve)
    pol        0 positive, 1 negative

The token count stays that of one spectrum (max_peaks, top by max_it), unlike the set model.
Spectrum-level conditioning: majority adduct / polarity / instrument, mean energy, precursor of
the majority polarity, number of spectra and distinct energies. fp16-safe; numpy merging, so the
same code runs in training workers and at inference.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.models import featurize as feat
from casmi.models.encoders import EncoderConfig, Fourier, MolEncoder

N_EXTRA = 8  # per-peak features after mz: max_it mean_it freq spread ce_peak ce_known slope pol


@dataclass(frozen=True)
class MergedConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    n_fourier: int = 32
    mz_min_period: float = 0.01
    mz_max_period: float = 1000.0
    d_emb: int = 256
    fp_bits: int = 2048
    mol_hidden: int = 1024
    max_peaks: int = 96  # merged tokens
    per_spectrum_peaks: int = 64  # each spectrum's top peaks before merging (as at inference)
    tol_ppm: float = 10.0
    tol_da: float = 0.003
    z_head: bool = False  # fingerprint-bit logits head (f·z score, as setfp / reference FPNet)
    score_mode: str = "emb"  # emb | fz | sum (inference; overridable after loading)
    fz_weight: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _rank(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r


def merge(spectra, ces, modes, precs, cfg: MergedConfig):
    """spectra: list of (mz, it) (m/z-sorted, max 1); ces (eV, < 0 unknown); modes 0/1;
    precs: precursor m/z per spectrum. Returns (tokens (max_peaks, 1 + N_EXTRA) float32,
    mask (max_peaks,) bool, prec_by_token (max_peaks,) float32)."""
    rows = []  # (mz, it, spectrum index)
    for s, (mz, it) in enumerate(spectra):
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        if len(mz) > cfg.per_spectrum_peaks:
            keep = np.argpartition(-it, cfg.per_spectrum_peaks - 1)[: cfg.per_spectrum_peaks]
            mz, it = mz[keep], it[keep]
        rows.append(np.column_stack([mz, it, np.full(len(mz), s)]))
    p = cfg.max_peaks
    tok = np.zeros((p, 1 + N_EXTRA), np.float32)
    mask = np.zeros(p, bool)
    ptok = np.zeros(p, np.float32)
    if not rows or sum(len(r) for r in rows) == 0:
        return tok, mask, ptok
    allp = np.concatenate(rows)
    ces = np.asarray(ces, np.float64)
    modes = np.asarray(modes, np.int64)
    precs = np.asarray(precs, np.float64)
    pol_of = modes[allp[:, 2].astype(int)]
    out = []
    for pol in (0, 1):
        sel = allp[pol_of == pol]
        if not len(sel):
            continue
        spec_ids = np.flatnonzero(modes == pol)
        n_s = len(spec_ids)
        e = ces[spec_ids]
        ek = e >= 0
        n_ce = len(np.unique(np.round(e[ek]))) if ek.any() else 0
        prec = float(np.median(precs[spec_ids]))
        sel = sel[np.argsort(sel[:, 0], kind="stable")]
        # greedy clustering along m/z: a new cluster when the gap exceeds the tolerance
        tol = np.maximum(sel[:, 0] * cfg.tol_ppm * 1e-6, cfg.tol_da)
        brk = np.flatnonzero(np.diff(sel[:, 0]) > tol[1:]) + 1
        for c in np.split(np.arange(len(sel)), brk):
            mz, it, sid = sel[c, 0], sel[c, 1], sel[c, 2].astype(int)
            per = np.zeros(len(spectra))
            np.maximum.at(per, sid, it)
            v = per[spec_ids]
            mzc = float((mz * it).sum() / max(it.sum(), 1e-12))
            spread = float(mz.std() / mzc * 1e6 / 10.0) if len(mz) > 1 else 0.0
            slope, ce_peak = 0.0, -0.01
            if n_ce >= 2:
                vv, ee = v[ek], e[ek]
                ce_peak = float(ee[np.argmax(vv)] / 100.0)
                if np.ptp(vv) > 0:
                    a, b = _rank(vv), _rank(ee)
                    slope = float(np.corrcoef(a, b)[0, 1]) if np.ptp(b) > 0 else 0.0
            elif ek.any():
                ce_peak = float(e[ek].mean() / 100.0)
            out.append(
                (
                    mzc,
                    v.max(),
                    v.mean(),
                    float((v > 0).mean()),
                    min(spread, 5.0),
                    ce_peak,
                    float(n_ce >= 2),
                    slope,
                    float(pol),
                    prec,
                    n_s,
                )
            )
    out.sort(key=lambda r: -r[1])
    out = out[:p]
    out.sort(key=lambda r: r[0])
    n = len(out)
    arr = np.array(out, np.float64)
    tok[:n] = arr[:, : 1 + N_EXTRA]
    mask[:n] = True
    ptok[:n] = arr[:, 9]
    return tok, mask, ptok


def merged_meta(adducts, modes, instruments, ces, precs):
    """Majority adduct / polarity / instrument (indices), mean known energy (-1 if none),
    precursor of the majority polarity, [n_spectra / 8, n_distinct_energies / 8]."""
    adducts, modes, instruments = (np.asarray(x, np.int64) for x in (adducts, modes, instruments))
    ces, precs = np.asarray(ces, np.float64), np.asarray(precs, np.float64)
    maj = int(np.bincount(modes, minlength=2).argmax())
    m = modes == maj
    ek = ces >= 0
    n_ce = len(np.unique(np.round(ces[ek]))) if ek.any() else 0
    return {
        "adduct": int(np.bincount(adducts[m]).argmax()),
        "mode": maj,
        "instrument": int(np.bincount(instruments).argmax()),
        "ce": float(ces[ek].mean()) if ek.any() else -1.0,
        "precursor_mz": float(np.median(precs[m])),
        "counts": np.array([len(ces) / 8.0, n_ce / 8.0], np.float32),
    }


class MergedEncoder(nn.Module):
    def __init__(self, cfg: MergedConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.fourier = Fourier(cfg.n_fourier, cfg.mz_min_period, cfg.mz_max_period)
        self.peak_in = nn.Sequential(
            nn.Linear(4 * cfg.n_fourier + N_EXTRA, d), nn.GELU(), nn.Linear(d, d)
        )
        self.adduct = nn.Embedding(len(feat.ADDUCTS), d)
        self.mode = nn.Embedding(len(feat.MODES), d)
        self.instrument = nn.Embedding(len(feat.INSTRUMENTS), d)
        self.ce = nn.Linear(4, d)  # [ce/100, known, n_spectra/8, n_ce/8]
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
        if cfg.z_head:
            self.z = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, cfg.fp_bits))

    def forward(self, *a):
        """L2-normalised embedding (B, d_emb)."""
        return self.heads(*a)[0]

    def heads(self, tokens, mask, ptok, adduct, mode, instrument, ce, counts, precursor_mz):
        """tokens (B, P, 1 + N_EXTRA), mask (B, P), ptok (B, P) per-token precursor; meta (B,)
        and counts (B, 2). Returns (emb (B, d_emb) L2-normalised, z (B, fp_bits) or None)."""
        mz = tokens[..., 0]
        loss = (ptok - mz).clamp(min=0)
        x = torch.cat([self.fourier(mz), self.fourier(loss), tokens[..., 1:]], -1)
        x = self.peak_in(x)
        known = (ce >= 0).float()
        meta = (
            self.adduct(adduct)
            + self.mode(mode)
            + self.instrument(instrument)
            + self.ce(torch.cat([torch.stack([ce.clamp(min=0) / 100.0, known], -1), counts], -1))
            + self.prec(self.fourier(precursor_mz))
        )
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1) + meta.unsqueeze(1), x], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        x = self.encoder(x, src_key_padding_mask=pad)
        h = self.norm(x[:, 0])
        z = self.z(h) if self.cfg.z_head else None
        return F.normalize(self.out(h), dim=-1), z


class MergedModel(nn.Module):
    def __init__(self, cfg: MergedConfig = MergedConfig()):
        super().__init__()
        self.cfg = cfg
        self.enc = MergedEncoder(cfg)
        self.mol = MolEncoder(
            EncoderConfig(
                fp_bits=cfg.fp_bits,
                mol_hidden=cfg.mol_hidden,
                dropout=cfg.dropout,
                d_emb=cfg.d_emb,
            )
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.score_mode = cfg.score_mode if cfg.z_head else "emb"
        self.fz_weight = cfg.fz_weight

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)

    def encode_batch(self, b: dict) -> torch.Tensor:
        return self.heads_batch(b)[0]

    def heads_batch(self, b: dict):
        return self.enc.heads(
            b["tokens"],
            b["mask"],
            b["ptok"],
            b["adduct"],
            b["mode"],
            b["instrument"],
            b["ce"],
            b["counts"],
            b["precursor_mz"],
        )

    def spec(self, peaks, mask, adduct, mode, instrument, ce, precursor_mz):
        """The S spectra of ONE molecule (ranker interface) -> (1, D) score row (see score_cols)."""
        pk, mk = peaks.cpu().numpy(), mask.cpu().numpy()
        spectra = [(pk[i, mk[i], 0], pk[i, mk[i], 1]) for i in range(len(pk))]
        c, md, pr = ce.cpu().numpy(), mode.cpu().numpy(), precursor_mz.cpu().numpy()
        tok, m, ptok = merge(spectra, c, md, pr, self.cfg)
        meta = merged_meta(adduct.cpu().numpy(), md, instrument.cpu().numpy(), c, pr)
        dev = peaks.device
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)[None]  # noqa: E731
        emb, z = self.enc.heads(
            t(tok),
            t(m, torch.bool),
            t(ptok),
            t(meta["adduct"], torch.long),
            t(meta["mode"], torch.long),
            t(meta["instrument"], torch.long),
            t(meta["ce"]),
            t(meta["counts"]),
            t(meta["precursor_mz"]),
        )
        if self.score_mode == "emb":
            return emb
        z = z.float()
        if self.score_mode == "fz":
            return z
        return torch.cat([emb, z * (self.fz_weight / 100.0)], -1)

    def score_cols(self, bits):
        """(C, fp_bits) -> (C, D) candidate columns matching ``spec`` (``self.mol`` is the
        MolEncoder, kept under that name so older checkpoints load)."""
        if self.score_mode == "emb":
            return self.mol(bits)
        if self.score_mode == "fz":
            return bits
        return torch.cat([self.mol(bits), bits], -1)

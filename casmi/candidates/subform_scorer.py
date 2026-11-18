"""Inference for the substructure model: score DB candidates of one query.

Each spectrum is annotated once per distinct candidate formula (casmi.annotate) and encoded;
a candidate's score is the Bernoulli log-likelihood of its Morgan2/2048 bits under the
predicted molecule bits, averaged over the query's spectra.
"""

from __future__ import annotations

import numpy as np
import torch

from casmi.annotate import ELEMENTS, annotate
from casmi.formula import parse_formula
from casmi.models import featurize as F
from casmi.models.subform import SubformConfig, SubformModel, bit_loglik


def load_subform(path: str, device: str = "cpu") -> SubformModel:
    ck = torch.load(f"{path}/best.pt", map_location=device, weights_only=False)
    m = SubformModel(SubformConfig(**ck["config"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


class SubformScorer:
    def __init__(self, path: str, device: str = "cpu", max_peaks: int = 64, max_spectra: int = 8):
        self.model = load_subform(path, device)
        self.dev = torch.device(device)
        self.max_peaks, self.max_spectra = max_peaks, max_spectra

    def _batch(self, formula, spectra, precursor_mz, adducts, modes, ces, instruments):
        p, n_el, b = self.max_peaks, len(ELEMENTS), len(spectra)
        a = {
            "mz": np.zeros((b, p), np.float32),
            "it": np.zeros((b, p), np.float32),
            "ok": np.zeros((b, p), bool),
            "counts": np.zeros((b, p, n_el), np.int64),
            "loss": np.zeros((b, p, n_el), np.int64),
            "ion": np.full((b, p), -1, np.int64),
            "ppm": np.zeros((b, p), np.float32),
            "n_alt": np.zeros((b, p), np.int64),
        }
        try:
            c = parse_formula(formula)
            parent = np.array([[min(c.get(e, 0), 255) for e in ELEMENTS]] * b, np.int64)
        except ValueError:
            parent = np.zeros((b, n_el), np.int64)
        for i, (mz, it) in enumerate(spectra):
            mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
            keep = mz < precursor_mz[i] - 0.5
            mz, it = mz[keep], it[keep]
            if len(mz) > p:
                sel = np.sort(np.argpartition(-it, p - 1)[:p])
                mz, it = mz[sel], it[sel]
            n = len(mz)
            if n == 0:
                continue
            an = annotate(formula, mz, float(precursor_mz[i]), adducts[i])
            a["mz"][i, :n], a["it"][i, :n], a["ok"][i, :n] = mz, it, an.ok
            a["counts"][i, :n] = np.clip(an.counts, 0, 255)
            a["loss"][i, :n] = np.clip(an.loss, 0, 255)
            a["ion"][i, :n], a["ppm"][i, :n], a["n_alt"][i, :n] = (
                an.ion,
                an.ppm,
                np.clip(an.n_alt, 0, 255),
            )
        ce = [_ce(v) for v in ces] if ces is not None else [-1.0] * b
        a.update(
            parent=parent,
            precursor_mz=np.asarray(precursor_mz, np.float32),
            adduct=np.array([F.ADDUCT_INDEX.get(x, F.ADDUCT_INDEX["other"]) for x in adducts]),
            mode=np.array([int(m == "negative") for m in modes]),
            instrument=np.array([F.INSTRUMENTS.index(F.instrument_family(x)) for x in instruments]),
            ce=np.asarray(ce, np.float32),
        )
        return {k: torch.from_numpy(v).to(self.dev) for k, v in a.items()}

    @torch.no_grad()
    def score(
        self,
        formulas,
        fp_packed,
        spectra,
        precursor_mz,
        adducts,
        modes,
        ces,
        instruments,
        all_scores: bool = False,
    ):
        """formulas (N,) candidate formulas; fp_packed (N, 256) uint8. Returns (N,) mean
        log-likelihood over the query's spectra (nan for candidates without a usable spectrum)."""
        k = self.max_spectra
        sp, pm, ad, mo = (
            spectra[:k],
            np.asarray(precursor_mz[:k], float),
            list(adducts[:k]),
            list(modes[:k]),
        )
        ce = list(ces[:k]) if ces is not None else None
        ins = list(instruments[:k]) if instruments is not None else ["other"] * len(sp)
        formulas = np.asarray(formulas, dtype=object)
        out = np.full(len(formulas), np.nan)
        cos, tan = out.copy(), out.copy()
        bits_all = (
            torch.from_numpy(np.unpackbits(np.asarray(fp_packed), axis=-1)[:, :2048])
            .float()
            .to(self.dev)
        )
        for f in set(formulas.tolist()):
            idx = np.flatnonzero(formulas == f)
            if not isinstance(f, str):
                continue
            b = self._batch(f, sp, pm, ad, mo, ce, ins)
            has = (b["it"] > 0).any(1)
            if not has.any():
                continue
            mol, _ = self.model(b)
            ll = bit_loglik(
                mol[has].float(), bits_all[idx].unsqueeze(0).expand(int(has.sum()), -1, -1)
            )
            out[idx] = ll.mean(0).cpu().numpy()
            if all_scores:
                p = torch.sigmoid(mol[has].float()).mean(0)  # (n_bits,) spectra-averaged
                bb = bits_all[idx]
                dot = bb @ p
                cos[idx] = (dot / (bb.norm(dim=1) * p.norm() + 1e-9)).cpu().numpy()
                tan[idx] = (dot / (bb.sum(1) + p.sum() - dot + 1e-9)).cpu().numpy()
        if all_scores:
            return {"ll": out, "cos": cos, "tan": tan}
        return out


def _ce(v) -> float:
    try:
        a = np.asarray(v, float).ravel()
        a = a[np.isfinite(a)]
        return float(a.mean()) if a.size else -1.0
    except (TypeError, ValueError):
        return -1.0

"""Batch sampler for contrastive training (numpy; no torch dependency).

Structure-balanced: pick a structure (enveda-180-only structures down-weighted, because that
library is drug-like and the test is NP-like), then one of its spectra. Hard negatives are other
DB structures within +-ppm of the positive's mass (from build_train_data's window index), topped
up with random DB structures when the pool is small.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from casmi.models import featurize as F


@dataclass(frozen=True)
class SamplerConfig:
    batch_size: int = 256
    n_hard: int = 16
    e180_weight: float = 0.5  # relative sampling weight of structures seen only in enveda-180
    holdout_frac: float = 0.01  # train structures held out for monitoring
    max_peaks: int = 64
    peak_dropout: float = 0.0  # augmentation: drop each peak (never the base peak) with this prob
    seed: int = 0
    # family-aware training (scripts/build_struct_meta.py; EXPERIMENTS 2026-11-17)
    struct_meta: str = ""  # artifacts/train/struct_meta.parquet (db_row, max_tan_val, scaffold ...)
    exclude_val_sim: float = 0.0  # drop training structures this similar to a validation answer
    family_power: float = 0.0  # positive weight *= scaffold-family size ** -family_power
    near_neg_frac: float = 0.0  # share of hard negatives = the window's most similar structures
    holdout_by_family: bool = False  # monitoring holdout = whole scaffold families

    def to_dict(self) -> dict:
        return asdict(self)


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def tanimoto_packed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto of one bit-packed fingerprint ``a`` (256 uint8) against rows of ``b``."""
    inter = _POPCOUNT[a & b].sum(1, dtype=np.int32)
    union = _POPCOUNT[a | b].sum(1, dtype=np.int32)
    return inter / np.maximum(union, 1)


class ContrastiveSampler:
    def __init__(self, lib, fp: np.ndarray, index_path: str, cfg: SamplerConfig = SamplerConfig()):
        """lib: SpectralLibrary; fp: (N_db, 256) packed fingerprints (may be a memmap)."""
        self.lib, self.fp, self.cfg = lib, fp, cfg
        z = np.load(Path(index_path))
        self.rows, self.struct = z["rows"], z["struct"]
        self.ce, self.inst = z["ce"], z["instrument"]
        self.win_lo, self.win_hi = z["win_lo"], z["win_hi"]
        is_e180 = z["is_e180"]
        order = np.argsort(self.struct, kind="stable")
        self.u, start, counts = np.unique(self.struct[order], return_index=True, return_counts=True)
        self.order, self.start, self.counts = order, start, counts
        only_e180 = np.minimum.reduceat(is_e180[order].astype(np.int8), start).astype(bool)
        w = np.where(only_e180, cfg.e180_weight, 1.0)
        rng = np.random.default_rng(cfg.seed)
        keep, family = np.ones(len(self.u), bool), None
        if cfg.struct_meta:
            import pandas as pd

            sm = pd.read_parquet(cfg.struct_meta).set_index("db_row").reindex(self.u)
            if cfg.exclude_val_sim > 0:  # family-level holdout (no training structure near a
                keep &= ~(sm.max_tan_val.to_numpy(float) >= cfg.exclude_val_sim)  # val answer)
            if cfg.family_power > 0:
                fam = np.nan_to_num(sm.fam_size.to_numpy(float), nan=1.0)
                w = w * fam**-cfg.family_power
            family = sm.scaffold.fillna("").to_numpy().astype(str)
            family[family == ""] = [f"_{r}" for r in self.u[family == ""]]
        if cfg.holdout_by_family and family is not None:
            fams = np.unique(family)
            held = set(fams[rng.random(len(fams)) < cfg.holdout_frac])
            hold = np.array([f in held for f in family])
        else:
            hold = rng.random(len(self.u)) < cfg.holdout_frac
        self.n_excluded = int((~keep).sum())
        self.train_s, self.hold_s = np.flatnonzero(~hold & keep), np.flatnonzero(hold & keep)
        self.p_train = w[self.train_s] / w[self.train_s].sum()
        self.rng = rng
        meta = lib.meta
        self.adduct_idx = (
            meta.adduct.map(F.ADDUCT_INDEX)
            .fillna(F.ADDUCT_INDEX["other"])
            .astype(np.int64)
            .to_numpy()
        )
        self.mode_idx = (meta.ionization_mode.to_numpy() == "negative").astype(np.int64)
        self.prec = meta.precursor_mz.to_numpy().astype(np.float32)

    def __len__(self) -> int:
        return len(self.train_s)

    def _spectrum_batch(self, k: np.ndarray, augment: bool = False) -> dict:
        """k: positions into self.rows."""
        p, pd = self.cfg.max_peaks, self.cfg.peak_dropout
        b = len(k)
        peaks = np.zeros((b, p, 2), np.float32)
        mask = np.zeros((b, p), bool)
        r = self.rows[k]
        for i, row in enumerate(r):
            mz, it = self.lib.spectrum(row)
            if augment and pd > 0 and len(mz) > 1:
                keep = self.rng.random(len(mz)) >= pd
                keep[np.argmax(it)] = True  # the base peak stays, so normalisation is unchanged
                mz, it = mz[keep], it[keep]
            if len(mz) > p:
                keep = np.sort(np.argpartition(-it, p - 1)[:p])
                mz, it = mz[keep], it[keep]
            n = len(mz)
            peaks[i, :n, 0], peaks[i, :n, 1], mask[i, :n] = mz, it, True
        return {
            "peaks": peaks,
            "mask": mask,
            "adduct": self.adduct_idx[r],
            "mode": self.mode_idx[r],
            "instrument": self.inst[k].astype(np.int64),
            "ce": self.ce[k],
            "precursor_mz": self.prec[r],
        }

    def _hard_negatives(self, pos: np.ndarray) -> np.ndarray:
        k = self.cfg.n_hard
        out = np.empty((len(pos), k), np.int64)
        n_db = len(self.fp)
        k_near = int(round(k * self.cfg.near_neg_frac))
        for i, s in enumerate(pos):
            lo, hi = self.win_lo[s], self.win_hi[s]
            pool = hi - lo - 1
            if pool >= k and k_near > 0:
                # the window's most similar structures (look-alikes) + random isomers
                cand = np.delete(np.arange(lo, hi), s - lo)
                if len(cand) > 4096:
                    cand = self.rng.choice(cand, size=4096, replace=False)
                sims = tanimoto_packed(np.asarray(self.fp[s]), np.asarray(self.fp[cand]))
                sims[sims >= 0.999] = -1.0  # identical fingerprints cannot be told apart
                near = cand[np.argsort(-sims, kind="stable")[:k_near]]
                rest = np.setdiff1d(cand, near, assume_unique=True)
                c = np.concatenate([near, self.rng.choice(rest, size=k - k_near, replace=False)])
            elif pool >= k:
                c = self.rng.choice(pool, size=k, replace=False) + lo
                c[c >= s] += 1  # skip the positive itself
            else:
                c = np.concatenate(
                    [
                        np.delete(np.arange(lo, hi), s - lo),
                        self.rng.integers(0, n_db, size=k - pool),
                    ]
                )
            out[i] = c
        return out

    def batch(self, holdout: bool = False) -> dict:
        cfg = self.cfg
        if holdout:
            s = self.rng.choice(
                self.hold_s, size=min(cfg.batch_size, len(self.hold_s)), replace=False
            )
        else:
            s = self.rng.choice(self.train_s, size=cfg.batch_size, replace=False, p=self.p_train)
        pick = self.start[s] + (self.rng.random(len(s)) * self.counts[s]).astype(np.int64)
        k = self.order[pick]
        out = self._spectrum_batch(k, augment=not holdout)
        pos = self.struct[k]
        neg = self._hard_negatives(pos)
        # fingerprints stay bit-packed (uint8) here; unpack on the training device
        out["pos_fp"] = np.ascontiguousarray(self.fp[pos])
        out["neg_fp"] = np.ascontiguousarray(self.fp[neg.ravel()]).reshape(len(pos), cfg.n_hard, -1)
        return out


# ------------------------------------------------------------- parallel batches

_WORKER_SAMPLER: ContrastiveSampler | None = None


def _worker_init(seed: int, counter) -> None:
    with counter.get_lock():
        wid = counter.value
        counter.value += 1
    _WORKER_SAMPLER.rng = np.random.default_rng([seed, wid + 1])


def _worker_batch(holdout: bool = False) -> dict:
    return _WORKER_SAMPLER.batch(holdout=holdout)


class BatchStream:
    """Batches from forked worker processes (the sampler is inherited copy-on-write, so the
    library is loaded once). Each worker has its own RNG stream; the order is nondeterministic."""

    def __init__(self, sampler: ContrastiveSampler, workers: int, seed: int = 0, depth: int = 0):
        import multiprocessing as mp
        from collections import deque

        global _WORKER_SAMPLER
        _WORKER_SAMPLER = sampler
        ctx = mp.get_context("fork")
        self.pool = ctx.Pool(workers, initializer=_worker_init, initargs=(seed, ctx.Value("i", 0)))
        self.q = deque(self.pool.apply_async(_worker_batch) for _ in range(depth or 3 * workers))

    def next(self) -> dict:
        b = self.q.popleft().get()
        self.q.append(self.pool.apply_async(_worker_batch))
        return b

    def close(self) -> None:
        self.pool.terminate()

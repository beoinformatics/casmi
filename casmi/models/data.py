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

from casmi import chem
from casmi.formula import M_PROTON
from casmi.models import featurize as F
from casmi.models.dreams import to_input


@dataclass(frozen=True)
class SamplerConfig:
    batch_size: int = 256
    n_hard: int = 16
    e180_weight: float = 0.5  # relative sampling weight of structures seen only in enveda-180
    holdout_frac: float = 0.01  # train structures held out for monitoring
    max_peaks: int = 64
    peak_dropout: float = 0.0  # augmentation: drop each peak (never the base peak) with this prob
    seed: int = 0
    mode_only: str = ""  # "negative" / "positive": keep only spectra of that ionization mode
    # family-aware training (scripts/build_struct_meta.py; EXPERIMENTS 2026-11-17)
    struct_meta: str = ""  # artifacts/train/struct_meta.parquet (db_row, max_tan_val, scaffold ...)
    exclude_val_sim: float = 0.0  # drop training structures this similar to a validation answer
    family_power: float = 0.0  # positive weight *= scaffold-family size ** -family_power
    near_neg_frac: float = 0.0  # share of hard negatives = the window's most similar structures
    holdout_by_family: bool = False  # monitoring holdout = whole scaffold families
    # set mode (casmi/models/setfp.py): k spectra of one structure per example
    set_k: int = 0  # max spectra per example; 0 = single-spectrum batches
    set_p1: float = 0.25  # share of examples with a single spectrum
    set_same_inst: float = 0.5  # share of multi-spectrum examples drawn from one instrument
    int_jitter: float = 0.0  # augmentation: intensity *= lognormal(0, int_jitter), max -> 1
    mz_jitter_ppm: float = 0.0  # augmentation: m/z *= 1 + N(0, ppm * 1e-6)
    merged: bool = False  # set draws merged into one consensus peak list (casmi/models/merged.py)
    # non-test adducts (dimers, multiply charged, ...): precursor re-centred on the monomer
    # [M+H]+ / [M-H]- and peaks above it + 2 Da dropped (index built with --all-adducts)
    monomer_view: bool = False
    # frozen DreaMS summaries (N_index, 2048) float16, aligned with the index rows
    # (casmi/models/dreams_adapter.py); batches then carry "emb" instead of peaks
    dreams_cache: str = ""
    # DreaMS fine-tuning: batches carry DreaMS inputs "dspec" (B, K, 1 + n, 2) built live
    # from the (augmented) library spectra instead of cached summaries
    dreams_live: bool = False
    dreams_peaks: int = 100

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
        if cfg.mode_only:  # train on one polarity only (negative-mode fine-tune, 27 Nov)
            m = lib.meta.ionization_mode.to_numpy()[self.rows] == cfg.mode_only
            self.rows, self.struct, self.ce, self.inst = (
                self.rows[m],
                self.struct[m],
                self.ce[m],
                self.inst[m],
            )
            is_e180 = is_e180[m]  # win_lo / win_hi are per DB row: unchanged
            print(f"mode_only {cfg.mode_only}: {int(m.sum()):,} of {len(m):,} spectra", flush=True)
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
        self.w_u = w  # per-structure sampling weight (subclasses re-normalise after filtering)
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
        self.cap = np.full(len(meta), np.inf, np.float32)
        if cfg.monomer_view:
            other = ~meta.adduct.isin(chem.TEST_ADDUCTS).to_numpy()
            sign = np.where(self.mode_idx == 1, -1.0, 1.0)
            mono = (meta.mass.to_numpy() + sign * M_PROTON).astype(np.float32)
            self.prec = np.where(other, mono, self.prec).astype(np.float32)
            self.cap = np.where(other, mono + 2.0, np.inf).astype(np.float32)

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
            if augment and self.cfg.int_jitter > 0 and len(it):
                it = it * np.exp(self.rng.normal(0, self.cfg.int_jitter, len(it)))
                it = (it / it.max()).astype(np.float32)
            if augment and self.cfg.mz_jitter_ppm > 0 and len(mz):
                mz = mz * (1 + self.rng.normal(0, self.cfg.mz_jitter_ppm * 1e-6, len(mz)))
                mz = mz.astype(np.float32)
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

    def _pick_set(self, s: int) -> np.ndarray:
        """Positions (into self.rows) of 1..set_k spectra of structure index ``s``."""
        cfg = self.cfg
        members = self.order[self.start[s] : self.start[s] + self.counts[s]]
        if len(members) == 1 or self.rng.random() < cfg.set_p1:
            return members[self.rng.integers(len(members)) :][:1]
        if self.rng.random() < cfg.set_same_inst:
            inst = self.inst[members]
            same = members[inst == inst[self.rng.integers(len(members))]]
            if len(same) >= 2:
                members = same
        k = int(self.rng.integers(2, min(cfg.set_k, len(members)) + 1))
        return self.rng.choice(members, size=k, replace=False)

    def batch_set(self, holdout: bool = False) -> dict:
        """Set batches: peaks (B, K, P, 2), mask (B, K, P), smask (B, K), per-spectrum meta
        (B, K); K = set_k; absent spectra are zero-padded with smask False."""
        cfg = self.cfg
        pool = self.hold_s if holdout else self.train_s
        n = min(cfg.batch_size, len(pool))
        s = self.rng.choice(pool, size=n, replace=False, p=None if holdout else self.p_train)
        picks = [self._pick_set(int(x)) for x in s]
        flat = np.concatenate(picks)
        sb = self._spectrum_batch(flat, augment=not holdout)
        kmax, p = cfg.set_k, cfg.max_peaks
        out = {
            "peaks": np.zeros((n, kmax, p, 2), np.float32),
            "mask": np.zeros((n, kmax, p), bool),
            "smask": np.zeros((n, kmax), bool),
            "adduct": np.zeros((n, kmax), np.int64),
            "mode": np.zeros((n, kmax), np.int64),
            "instrument": np.zeros((n, kmax), np.int64),
            "ce": np.full((n, kmax), -1.0, np.float32),
            "precursor_mz": np.zeros((n, kmax), np.float32),
        }
        j = 0
        for i, pk in enumerate(picks):
            m = len(pk)
            for key in ("peaks", "mask", "adduct", "mode", "instrument", "ce", "precursor_mz"):
                out[key][i, :m] = sb[key][j : j + m]
            out["smask"][i, :m] = True
            j += m
        pos = self.struct[[pk[0] for pk in picks]]
        neg = self._hard_negatives(pos)
        out["pos_fp"] = np.ascontiguousarray(self.fp[pos])
        out["neg_fp"] = np.ascontiguousarray(self.fp[neg.ravel()]).reshape(n, cfg.n_hard, -1)
        return out

    def _raw(self, row: int, augment: bool):
        """One library spectrum with the configured augmentations, no peak cap."""
        cfg = self.cfg
        mz, it = self.lib.spectrum(row)
        mz, it = np.asarray(mz, np.float32), np.asarray(it, np.float32)
        if np.isfinite(self.cap[row]):
            keep = mz <= self.cap[row]
            mz, it = mz[keep], it[keep]
            if len(it) and it.max() > 0:
                it = (it / it.max()).astype(np.float32)
        if not augment or len(mz) == 0:
            return mz, it
        if cfg.peak_dropout > 0 and len(mz) > 1:
            keep = self.rng.random(len(mz)) >= cfg.peak_dropout
            keep[np.argmax(it)] = True
            mz, it = mz[keep], it[keep]
        if cfg.int_jitter > 0:
            it = it * np.exp(self.rng.normal(0, cfg.int_jitter, len(it)))
            it = (it / it.max()).astype(np.float32)
        if cfg.mz_jitter_ppm > 0:
            mz = mz * (1 + self.rng.normal(0, cfg.mz_jitter_ppm * 1e-6, len(mz)))
            mz = mz.astype(np.float32)
        return mz, it

    def batch_merged(self, holdout: bool = False) -> dict:
        """Set draws (as batch_set) merged per example: tokens (B, P, 9), mask, ptok, meta."""
        from casmi.models.merged import MergedConfig, merge, merged_meta

        cfg = self.cfg
        mcfg = getattr(self, "merge_cfg", None) or MergedConfig()
        pool = self.hold_s if holdout else self.train_s
        n = min(cfg.batch_size, len(pool))
        s = self.rng.choice(pool, size=n, replace=False, p=None if holdout else self.p_train)
        p = mcfg.max_peaks
        out = {
            "tokens": np.zeros((n, p, 9), np.float32),
            "mask": np.zeros((n, p), bool),
            "ptok": np.zeros((n, p), np.float32),
            "adduct": np.zeros(n, np.int64),
            "mode": np.zeros(n, np.int64),
            "instrument": np.zeros(n, np.int64),
            "ce": np.zeros(n, np.float32),
            "counts": np.zeros((n, 2), np.float32),
            "precursor_mz": np.zeros(n, np.float32),
        }
        hyb = mcfg.dreams
        if hyb:  # DreaMS inputs per spectrum + each merged token's source peaks
            t = 1 + mcfg.per_spectrum_peaks
            out["dspec"] = np.zeros((n, cfg.set_k, t, 2), np.float32)
            out["smask"] = np.zeros((n, cfg.set_k), bool)
            out["src"] = np.full((n, p, mcfg.dreams_m), -1, np.int64)
            out["srcw"] = np.zeros((n, p, mcfg.dreams_m), np.float32)
        pos = np.empty(n, np.int64)
        for i, x in enumerate(s):
            k = self._pick_set(int(x))
            r = self.rows[k]
            spectra = [self._raw(int(row), not holdout) for row in r]
            ces = self.ce[k].astype(np.float64)
            modes, precs = self.mode_idx[r], self.prec[r]
            if hyb:
                tok, m, ptok, ds, src, srcw = merge(
                    spectra, ces, modes, precs, mcfg, with_sources=True
                )
                out["dspec"][i, : len(ds)], out["smask"][i, : len(ds)] = ds, True
                out["src"][i], out["srcw"][i] = src, srcw
            else:
                tok, m, ptok = merge(spectra, ces, modes, precs, mcfg)
            meta = merged_meta(self.adduct_idx[r], modes, self.inst[k], ces, precs)
            out["tokens"][i], out["mask"][i], out["ptok"][i] = tok, m, ptok
            for key in ("adduct", "mode", "instrument", "ce", "counts", "precursor_mz"):
                out[key][i] = meta[key]
            pos[i] = self.struct[k[0]]
        neg = self._hard_negatives(pos)
        out["pos_fp"] = np.ascontiguousarray(self.fp[pos])
        out["neg_fp"] = np.ascontiguousarray(self.fp[neg.ravel()]).reshape(n, cfg.n_hard, -1)
        out["pos_row"], out["neg_row"] = pos, neg  # candidate-DB rows (structure models)
        return out

    def batch_dreams(self, holdout: bool = False) -> dict:
        """Set draws of cached DreaMS summaries: emb (B, K, 2048), smask (B, K), meta (B, K);
        with ``dreams_live`` DreaMS inputs dspec (B, K, 1 + n, 2) instead of emb."""
        cfg = self.cfg
        live = cfg.dreams_live
        if not live and getattr(self, "_dcache", None) is None:
            self._dcache = np.load(cfg.dreams_cache, mmap_mode="r")
        pool = self.hold_s if holdout else self.train_s
        n = min(cfg.batch_size, len(pool))
        s = self.rng.choice(pool, size=n, replace=False, p=None if holdout else self.p_train)
        kmax = cfg.set_k
        out = {
            **(
                {"dspec": np.zeros((n, kmax, 1 + cfg.dreams_peaks, 2), np.float32)}
                if live
                else {"emb": np.zeros((n, kmax, self._dcache.shape[1]), np.float16)}
            ),
            "smask": np.zeros((n, kmax), bool),
            "adduct": np.zeros((n, kmax), np.int64),
            "mode": np.zeros((n, kmax), np.int64),
            "instrument": np.zeros((n, kmax), np.int64),
            "ce": np.full((n, kmax), -1.0, np.float32),
            "precursor_mz": np.zeros((n, kmax), np.float32),
        }
        pos = np.empty(n, np.int64)
        for i, x in enumerate(s):
            k = np.sort(self._pick_set(int(x)))
            r, m = self.rows[k], len(k)
            if live:  # peak-level augmentation (int / m/z jitter, dropout) as other models
                sp = [self._raw(int(row), not holdout) for row in r]
                out["dspec"][i, :m] = to_input(sp, self.prec[r], cfg.dreams_peaks)
            else:
                e = self._dcache[k].astype(np.float32)
                if not holdout and cfg.int_jitter > 0:  # feature noise as augmentation
                    e = e + self.rng.normal(0, 0.05, e.shape).astype(np.float32) * e.std()
                out["emb"][i, :m] = e
            out["smask"][i, :m] = True
            out["adduct"][i, :m] = self.adduct_idx[r]
            out["mode"][i, :m] = self.mode_idx[r]
            out["instrument"][i, :m] = self.inst[k]
            out["ce"][i, :m] = self.ce[k]
            out["precursor_mz"][i, :m] = self.prec[r]
            pos[i] = self.struct[k[0]]
        neg = self._hard_negatives(pos)
        out["pos_fp"] = np.ascontiguousarray(self.fp[pos])
        out["neg_fp"] = np.ascontiguousarray(self.fp[neg.ravel()]).reshape(n, cfg.n_hard, -1)
        return out

    def batch(self, holdout: bool = False) -> dict:
        cfg = self.cfg
        if cfg.dreams_cache or cfg.dreams_live:
            return self.batch_dreams(holdout)
        if cfg.merged:
            return self.batch_merged(holdout)
        if cfg.set_k:
            return self.batch_set(holdout)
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

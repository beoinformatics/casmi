"""Diversity-aware allocation of the 25 output slots (meta/ideas_plan.md, idea 2).

MRR@25 pays for the first correct guess only, so when the ranker is unsure the slots should hedge
across distinct structures instead of listing isomers of the top hypothesis. Maximal marginal
relevance: pick slot by slot the candidate maximising

    z(score) - lam * max Tanimoto(candidate, already selected)

with z the score standardised over the considered candidates (lam is in standard deviations;
lam = 0 reproduces the plain ranking). Fingerprints are the DB's packed Morgan bits.
"""

from __future__ import annotations

import numpy as np

from casmi.models.data import tanimoto_packed


def diversify(
    scores: np.ndarray, fps: np.ndarray, lam: float, n_out: int, top: int = 200
) -> np.ndarray:
    """Indices into ``scores`` in output order. Only the ``top`` best by score are considered;
    rows whose fingerprint is all zero (unknown) take no part in the similarity penalty."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    if lam <= 0 or n_out >= n:
        return order[:n_out] if lam <= 0 else order
    pool = order[: min(top, n)]
    s = scores[pool]
    sd = s.std()
    z = (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)
    fp = np.asarray(fps)[pool]
    known = fp.any(axis=1)
    max_sim = np.zeros(len(pool))
    taken = np.zeros(len(pool), dtype=bool)
    chosen = []
    for _ in range(min(n_out, len(pool))):
        val = z - lam * max_sim
        val[taken] = -np.inf
        i = int(np.argmax(val))
        taken[i] = True
        chosen.append(pool[i])
        if known[i]:
            sim = tanimoto_packed(fp[i], fp)
            sim[~known] = 0.0
            max_sim = np.maximum(max_sim, sim)
    rest = [i for i in order if i not in set(chosen)]
    return np.array(chosen + rest, dtype=np.int64)

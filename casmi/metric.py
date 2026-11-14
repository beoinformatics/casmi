"""MRR@25, behaviourally identical to the official Kaggle metric.

Source of truth: https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank (pulled to
data/external/official_metric/, not vendored; parity is checked in tests/test_metric_parity.py).

Rules (from the official code):
* submission: one row per molecule, `molecule_id,smiles`; `smiles` = guesses joined by ';'.
  Guesses are stripped, empty ones dropped; > max_rank guesses, duplicate ids, NaN, missing
  columns or an empty submission are errors.
* solution `smiles` may hold several accepted structures joined by ','.
* rank = position in the list (unparsable guesses still occupy their slot); the score per
  molecule is 1/rank of the first guess whose InChIKey14 is accepted, else 0. Molecules
  missing from the submission score 0. The final score is the mean over solution molecules.
* InChIKey14 = `chem.inchikey14` (stereo stripped, then RDKit tautomer canonicalisation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.chem import heavy_atom_composition, inchikey14

MAX_RANK = 25


class SubmissionError(ValueError):
    """Mirrors the official ParticipantVisibleError."""


class SolutionError(ValueError):
    """Mirrors the official HostVisibleError for a broken answer key."""


def parse_guesses(raw: str) -> list[str]:
    return [g for g in (c.strip() for c in str(raw).split(";")) if g]


def validate_submission(submission: pd.DataFrame, max_rank: int = MAX_RANK) -> dict[str, list]:
    required = ["molecule_id", "smiles"]
    if not all(c in submission.columns for c in required):
        raise SubmissionError(f"Missing columns: {required}")
    if len(submission) == 0:
        raise SubmissionError("Submission is empty")
    if submission[required].isna().any().any():
        raise SubmissionError("NaN in required columns")
    if submission["molecule_id"].duplicated().any():
        raise SubmissionError("Each molecule_id must appear exactly once")
    out = {}
    for mid, raw in zip(submission["molecule_id"], submission["smiles"], strict=True):
        g = parse_guesses(raw)
        if not g:
            raise SubmissionError(f"No guesses for molecule_id {mid}")
        if len(g) > max_rank:
            raise SubmissionError(
                f"At most {max_rank} semicolon-separated guesses per molecule_id, "
                f"got {len(g)} for {mid}"
            )
        out[mid] = g
    return out


def _accepted(solution: pd.DataFrame) -> dict[str, tuple[set, set]]:
    sol = {}
    for mid, smi in zip(solution["molecule_id"], solution["smiles"], strict=True):
        cands = [s for s in (smi if isinstance(smi, str) else "").split(",") if s]
        if not cands:
            raise SolutionError(f"Solution has no answer SMILES for molecule_id {mid}")
        iks = {k for k in map(inchikey14, cands) if k}
        keys = {k for k in map(heavy_atom_composition, cands) if k}
        if not iks or not keys:
            raise SolutionError(f"Solution SMILES for molecule_id {mid} could not be parsed")
        sol[mid] = (iks, keys)
    return sol


def reciprocal_ranks(
    solution: pd.DataFrame, submission: pd.DataFrame, max_rank: int = MAX_RANK
) -> pd.Series:
    """Per-molecule reciprocal rank, indexed by solution molecule_id (in solution order)."""
    if max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    guesses = validate_submission(submission, max_rank)
    rr = {}
    for mid, (acceptable, keys) in _accepted(solution).items():
        r = 0.0
        for rank, g in enumerate(guesses.get(mid, []), 1):
            # Cheap gate: same InChIKey14 implies same heavy-atom composition.
            if heavy_atom_composition(g) not in keys:
                continue
            if inchikey14(g) in acceptable:
                r = 1.0 / rank
                break
        rr[mid] = r
    return pd.Series(rr, name="rr", dtype=float)


def score(solution: pd.DataFrame, submission: pd.DataFrame, max_rank: int = MAX_RANK) -> float:
    return float(np.mean(reciprocal_ranks(solution, submission, max_rank).to_numpy()))

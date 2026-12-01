"""Shared helper: cross-fitted log likelihood ratio of the library score (as lib_lr_eval.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lib_lr_eval import apply, log_lr


def llr_table(w: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(w))
    for split in w.split.unique():
        fit, tgt = (w.split != split).to_numpy(), (w.split == split).to_numpy()
        t = log_lr(w.loc[fit & w.is_answer.to_numpy(), "L"].dropna().to_numpy(),
                   w.loc[fit & ~w.is_answer.to_numpy(), "L"].dropna().to_numpy())  # fmt: skip
        out[tgt] = apply(t, w.loc[tgt, "L"].to_numpy(float))
    return out

"""np_tune within-formula MRR of a formula-word checkpoint (the trainer's decision metric), on the
same sets as scripts/np_tune_reference.py (np_tune_set; isomers from in_train | in_coconut).

    python scripts/np_tune_formulaword.py --model artifacts/models/formulaword_v1/model.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulaword_gate import load_model  # noqa: E402
from train_formulaword import eval_np_tune, np_tune_set  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="artifacts/formula_words")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--timstof-only", action="store_true")
    ap.add_argument("--hide-ce", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    structs = pd.read_parquet(Path(a.data) / "structures.parquet").set_index("struct")
    tune, t = np_tune_set(
        Path(a.data), structs, a.db, 19, 4, timstof_only=a.timstof_only, hide_ce=a.hide_ce
    )
    e = eval_np_tune(load_model(a.model), tune, t, torch.device("cpu"), 1024)
    print(f"{a.model}: {e}")


if __name__ == "__main__":
    main()

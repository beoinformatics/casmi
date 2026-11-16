"""Build an LB probe submission from a notebook's submission.csv + diagnostics.csv.

    python scripts/lb_probe.py <out_dir> --keep hits      # predictions only where a library hit exists
    python scripts/lb_probe.py <out_dir> --keep nohits    # the complement

Molecules outside the kept subset get the dummy "C" (always wrong). With the subset share known
from the diagnostics, the probe's LB score decomposes the full submission's score:
score_full = share * MRR_subset + (1 - share) * MRR_rest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--keep", choices=["hits", "nohits"], default="hits")
    ap.add_argument("--min-cos", type=float, default=0.0, help="hit = n_hits > 0 and best_cos >= this")
    args = ap.parse_args()
    d = Path(args.out_dir)
    sub = pd.read_csv(d / "submission.csv")
    diag = pd.read_csv(d / "diagnostics.csv")
    hit = (diag.n_hits > 0) & (diag.best_cos >= args.min_cos)
    keep = set(diag.molecule_id[hit if args.keep == "hits" else ~hit])
    probe = sub.copy()
    probe.loc[~probe.molecule_id.isin(keep), "smiles"] = "C"
    out = d / f"probe_{args.keep}.csv"
    probe.to_csv(out, index=False)
    share = len(keep) / len(sub)
    print(f"{out}: {len(keep)} / {len(sub)} molecules kept (share {share:.3f})")


if __name__ == "__main__":
    main()

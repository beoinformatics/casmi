"""Merge evaluate.py shard results (``--shard i/n``) back into one result file.

    python scripts/merge_evals.py out/eval/fusion_tag_s0of8.json ... --out out/eval/fusion_tag.json

Shard i holds the queries i, i+n, i+2n, ... of the full query list, so the merged ``ranks`` /
``flags`` lists restore the original order (merged[k] = shard[k % n][k // n]); the MRR table is
recomputed from the ranks (over the flagged subset where the condition has flags).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts = {}
    for f in args.shards:
        m = re.search(r"_s(\d+)of(\d+)\.json$", f)
        if not m:
            raise SystemExit(f"not a shard file: {f}")
        parts[int(m.group(1))] = (int(m.group(2)), json.loads(Path(f).read_text()))
    n = {v[0] for v in parts.values()}
    if len(n) != 1 or sorted(parts) != list(range(next(iter(n)))):
        raise SystemExit(f"incomplete shards: have {sorted(parts)} of {n}")
    n = next(iter(n))
    base = parts[0][1]
    merged = {k: v for k, v in base.items() if k not in ("ranks", "flags", "table")}
    merged["ranks"], merged["flags"], merged["table"] = {}, {}, []
    for split in base["ranks"]:
        merged["ranks"][split], merged["flags"][split] = {}, {}
        row = {"split": split}
        for cond in base["ranks"][split]:
            seqs = [parts[i][1]["ranks"][split][cond] for i in range(n)]
            total = sum(len(s) for s in seqs)
            ranks = [seqs[k % n][k // n] for k in range(total)]
            merged["ranks"][split][cond] = ranks
            fl = None
            if cond in ("c1", "c1s", "c1x", "c2h") and cond in base.get("flags", {}).get(split, {}):
                fseqs = [parts[i][1]["flags"][split][cond] for i in range(n)]
                fl = [fseqs[k % n][k // n] for k in range(total)]
                merged["flags"][split][cond] = fl
            use = [r for r, f in zip(ranks, fl or [True] * total, strict=True) if f]
            row[cond] = sum(1.0 / r for r in use if r > 0) / len(use) if use else None
            row["n"] = total
        merged["table"].append(row)
    merged["shards"] = n
    Path(args.out).write_text(json.dumps(merged, indent=2, default=float))
    for row in merged["table"]:
        print(row)


if __name__ == "__main__":
    main()

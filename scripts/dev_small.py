"""Small-set development run (RunPod): train the cleavage model, then the isomer ranking check.

    python scripts/dev_small.py --out artifacts/models/dev_small --epochs 30 --hidden 256

Everything lands under --out: cleavage/ (model), rank_check.json, and the two logs. Meant to be
launched through scripts/runpod_train.py --script scripts/dev_small.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], log: Path) -> None:
    print("+ " + " ".join(cmd), flush=True)
    with log.open("w") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "warning" in line.lower():
                continue
            f.write(line)
            f.flush()
            print(line, end="", flush=True)
        p.wait()
    if p.returncode:
        raise SystemExit(f"{cmd[1]} failed with {p.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/models/dev_small")
    ap.add_argument("--data", default="artifacts/fragments_small")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-heavy", type=int, default=15)
    ap.add_argument("--decoys", type=int, default=30)
    ap.add_argument("--splits", nargs="*", default=["e180_holdout", "np_tune", "nplib_holdout"])
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--ce", default="artifacts/fragments_small/row_ce.npy")
    ap.add_argument("--pack", default="", help="query pack for the rank check (no library/DB)")
    ap.add_argument(
        "--ablation", action="store_true", help="also train/check a no-message-passing model"
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    variants = [("cleavage", args.layers)]
    if args.ablation:
        variants.append(("cleavage_l0", 0))
    for name, layers in variants:
        if not args.skip_train:
            run(
                [
                    py,
                    "scripts/train_cleavage.py",
                    "--data",
                    args.data,
                    "--epochs",
                    str(args.epochs),
                    "--hidden",
                    str(args.hidden),
                    "--layers",
                    str(layers),
                    "--lr",
                    str(args.lr),
                    "--out",
                    str(out / name),
                    *(["--ce", args.ce] if Path(args.ce).exists() else []),
                ],
                out / f"train_{name}.log",
            )
        run(
            [
                py,
                "scripts/cleavage_rank_check.py",
                "--model",
                str(out / name),
                "--splits",
                *args.splits,
                "--max-heavy",
                str(args.max_heavy),
                "--decoys",
                str(args.decoys),
                "--out",
                str(out / f"rank_check_{name}.json"),
                *(["--pack", args.pack] if args.pack else []),
            ],
            out / f"rank_check_{name}.log",
        )
    print("done in dev_small", flush=True)


if __name__ == "__main__":
    main()

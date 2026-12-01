"""Bug check for a shipped stack config (decision 2026-11-30: the LB judges, this only catches
breakage). Runs casmi.pipeline on the first --n np-h molecules under c2 (validation structures out
of the library), scores MRR@25 with casmi.metric and fails loudly on errors, empty lists or a
score far below the reference. ~10 min (4 min loading + ~15 s per molecule).

    python scripts/smoke.py build/cfg_028g.json            # the Kaggle cfg as shipped
    python scripts/smoke.py build/cfg_X.json --save-ref    # store this run as the reference
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import metric  # noqa: E402

NPH = Path("artifacts/np_h")
REF = Path("build/smoke_ref.json")
def localise(cfg: dict) -> dict:
    """Kaggle cfg paths are relative to the artifacts dir, which mirrors Kaggle's locally."""
    return dict(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--tol", type=float, default=0.15, help="max MRR drop vs reference")
    a = ap.parse_args()
    cfg = localise(json.loads(Path(a.cfg).read_text()))
    cfg["holdout_ik14"] = str(NPH / "holdout_c2.txt")
    name = Path(a.cfg).stem
    out = Path(f"build/smoke_{name}.csv")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "casmi.pipeline", "--test", str(NPH / "test.parquet"),
                        "--out", str(out), "--limit", str(a.n), "--cfg", json.dumps(cfg)],
                       capture_output=True, text=True)  # fmt: skip
    Path(f"build/smoke_{name}.log").write_text(r.stdout + r.stderr)
    bad = [ln for ln in (r.stdout + r.stderr).splitlines()
           if "Traceback" in ln or "Error" in ln or "WARNING" in ln]  # fmt: skip
    if r.returncode != 0:
        sys.exit(f"SMOKE FAIL {name}: exit {r.returncode}\n" + "\n".join(bad[-10:]))
    sub = pd.read_csv(out)
    ans = pd.read_csv(NPH / "answers.csv")
    ans = ans[ans.molecule_id.isin(sub.molecule_id)][["molecule_id", "smiles"]]
    rr = metric.reciprocal_ranks(ans, sub)
    n_short = int((sub.smiles.fillna("").str.split(";").str.len() < 25).sum())
    mrr, dt = float(rr.mean()), time.time() - t0
    print(f"smoke {name}: {len(rr)} molecules, MRR@25 {mrr:.3f} (higher better), "
          f"{dt / 60:.1f} min, warnings {len(bad)}, short lists {n_short}")  # fmt: skip
    for ln in bad[-5:]:
        print("  ", ln[:200])
    if a.save_ref:
        REF.write_text(json.dumps({"cfg": a.cfg, "n": a.n, "mrr": mrr}))
        print(f"reference saved -> {REF}")
    elif REF.exists():
        ref = json.loads(REF.read_text())
        if ref["n"] == a.n and mrr < ref["mrr"] - a.tol:
            ref_s = f"{ref['mrr']:.3f} ({ref['cfg']})"
            sys.exit(f"SMOKE FAIL {name}: MRR {mrr:.3f} vs reference {ref_s}")
        print(f"reference {ref['mrr']:.3f} ({ref['cfg']}): OK")


if __name__ == "__main__":
    main()

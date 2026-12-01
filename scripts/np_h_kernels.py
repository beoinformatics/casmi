"""Kaggle CPU kernels that run submitted versions on np-h (2026-11-28; scripts/build_np_h.py).

One private kernel per version (bindewald/casmi26-nph-<version>), cloned from a shipped inference
notebook (same datasets: artifacts, code, models, libext, db-np) plus the private dataset
bindewald/casmi26-np-h. The run cell runs the version's exact cfg three times on np_h/test.parquet:
c2-far (holdout_far.txt), c2 (holdout_c2.txt), c1 (query_rows.txt) -> /kaggle/working/
nph_<version>_<condition>.csv. No competition data is attached or read.

    python scripts/np_h_kernels.py --versions 026r 026k ... [--push]
    python scripts/np_h_kernels.py --fetch            # outputs -> build/np_h_out/
    python scripts/np_h_kernels.py --score            # MRR@25 per version x condition x split
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

TEMPLATE = Path("build/kaggle_kernel_028h")
NPH_DS = "bindewald/casmi26-np-h"
OUT = Path("build/np_h_out")
CONDS = {"c2-far": ("holdout_ik14", "holdout_far.txt"), "c2": ("holdout_ik14", "holdout_c2.txt"),
         "c1": ("holdout_rows", "query_rows.txt")}  # fmt: skip

RUN_CELL = '''import json, copy
from casmi import pipeline
CFG = json.loads({cfg!r})
nph = os.path.dirname(find("/kaggle/input/**/casmi_np_h.json"))
for cond, (key, fname) in {conds!r}.items():
    t1 = time.time()
    c = copy.deepcopy(CFG)
    c[key] = os.path.join(nph, fname)
    print(f"=== np-h {version!r} {{cond}}: {{key}} = {{fname}}", flush=True)
    pipeline.run(os.path.join(nph, "test.parquet"), root,
                 f"/kaggle/working/nph_{version}_{{cond}}.csv", cfg=c, db_path=None)
    print(f"=== np-h {version!r} {{cond}} done in {{time.time() - t1:.0f}}s", flush=True)
print(f"total {{time.time() - t0:.0f}}s")
'''


def make(version: str) -> Path:
    cfg = json.loads(Path(f"build/cfg_{version}.json").read_text())
    nb = json.loads((TEMPLATE / "inference.ipynb").read_text())
    cells = nb["cells"]
    i = next(j for j, c in enumerate(cells) if "from casmi import pipeline" in "".join(c["source"]))
    src = "".join(cells[i]["source"])
    head = src[: src.index("import json\nfrom casmi import pipeline")]
    cells[i] = copy.deepcopy(cells[i])
    body = RUN_CELL.format(cfg=json.dumps(cfg), conds=CONDS, version=version)
    cells[i]["source"] = (head + body).splitlines(keepends=True)
    cells[i]["outputs"] = []
    meta = json.loads((TEMPLATE / "kernel-metadata.json").read_text())
    meta.update(id=f"bindewald/casmi26-nph-{version}", title=f"casmi26-nph-{version}",
                competition_sources=[], is_private=True, enable_internet=False)  # fmt: skip
    meta["dataset_sources"] = [*meta["dataset_sources"], NPH_DS]
    d = Path(f"build/kaggle_nph_{version}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "inference.ipynb").write_text(json.dumps(nb, indent=1))
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="*", default=[])
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    for v in a.versions:
        d = make(v)
        print(f"{v}: {d}")
        if a.push:
            r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], capture_output=True,
                               text=True)  # fmt: skip
            print(" ", (r.stdout + r.stderr).strip().splitlines()[-1])
    if a.fetch:
        for d in sorted(Path("build").glob("kaggle_nph_*")):
            v = d.name.removeprefix("kaggle_nph_")
            s = subprocess.run(["kaggle", "kernels", "status", f"bindewald/casmi26-nph-{v}"],
                               capture_output=True, text=True).stdout.strip()  # fmt: skip
            print(v, s.splitlines()[-1] if s else "?")
            if "COMPLETE" in s or "ERROR" in s:
                (OUT / v).mkdir(parents=True, exist_ok=True)
                subprocess.run(["kaggle", "kernels", "output", f"bindewald/casmi26-nph-{v}", "-p",
                                str(OUT / v)], capture_output=True)  # fmt: skip
    if a.score:
        import pandas as pd

        from casmi import metric

        ans = pd.read_csv("artifacts/np_h/answers.csv")
        rows = []
        for f in sorted(p for p in OUT.glob("*/nph_*.csv") if ".rr." not in p.name):
            _, v, cond = f.stem.split("_", 2)
            sub = pd.read_csv(f)
            rr = metric.reciprocal_ranks(ans[["molecule_id", "smiles"]],
                                         sub[["molecule_id", "smiles"]])  # fmt: skip
            d = ans.assign(rr=ans.molecule_id.map(rr).fillna(0.0))
            for sp, g in d.groupby("split"):
                rows.append({"version": v, "cond": cond, "split": sp, "mrr": g.rr.mean()})
            d[["molecule_id", "split", "rr"]].to_csv(f.with_suffix(".rr.csv"), index=False)
        t = pd.DataFrame(rows).pivot_table(index="version", columns=["cond", "split"], values="mrr")
        print("np-h MRR@25 (higher better)")
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()

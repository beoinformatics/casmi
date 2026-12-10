"""Score the GLACIER diagnostic's candidate sets with our own models (like-for-like comparison).

Reads build/glacier_diag/data/{gl_in.json,info.csv} (truth + <= 9 same-formula DB decoys per
item, built by scripts/glacier_diag.py) and writes {mid: {smiles: score}} in GLACIER's result
format, so ``scripts/glacier_diag.py report --res <out>`` gives the same MRR table.

  python scripts/glacier_vs_ours.py --model dcut --out build/glacier_diag/ours_dcut.json
  python scripts/glacier_vs_ours.py --model lp   --out build/glacier_diag/ours_lp.json

Only conditions tims / orbi / qtof (tims_orb is a GLACIER token probe: same spectra as tims).
Resumable: results are saved every 25 items and existing mids are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from casmi import fork_overlay as fo


def frame(it):
    rows = []
    for sp in it["spectra"]:
        rows.append(
            dict(
                molecule_id=it["mid"],
                ms2_mzs=sp["mz"],
                ms2_normalized_intensities=sp["it"],
                precursor_mz=sp["prec"],
                adduct=sp["adduct"],
                ionization_mode=sp["mode"],
                collision_energy_ev=sp["ce_ev"],
                instrument_type=sp["instrument"],  # the real instrument, never GLACIER's token
            )
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dcut", "lp"], required=True)
    ap.add_argument("--diag", default="build/glacier_diag/data")
    ap.add_argument("--models-dir", default="artifacts/models")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = json.load(open(Path(a.diag) / "gl_in.json"))
    items = [it for it in items if it["mid"].split("|")[0] in ("tims", "orbi", "qtof")]
    out_p = Path(a.out)
    res = json.load(open(out_p)) if out_p.exists() else {}
    todo = [it for it in items if it["mid"] not in res]
    print(f"{a.model}: {len(items)} items, {len(res)} done, {len(todo)} to score", flush=True)
    if a.model == "dcut":
        ranker = fo.load_dcut(a.models_dir)

        def score(sub, test):
            return fo.dcut_scores(sub, test, ranker, 1e9, top_n=25, log=lambda *_: None)
    else:
        scorer = fo.load_scorer(a.models_dir)

        def score(sub, test):
            return fo.lp_scores(sub, test, scorer, 1e9, top_n=25, log=lambda *_: None)

    t0 = time.time()
    for n, it in enumerate(todo, 1):
        sub = pd.DataFrame({"molecule_id": [it["mid"]], "smiles": [";".join(it["cands"])]})
        try:
            res.update(score(sub, frame(it)))
        except Exception as e:  # one item never stops the run
            print(f"{it['mid']} failed: {type(e).__name__}: {e}", flush=True)
        if n % 25 == 0 or n == len(todo):
            json.dump(res, open(out_p, "w"))
            el = time.time() - t0
            print(f"{n}/{len(todo)}  {el:.0f}s  ({el / n:.2f}s/item)", flush=True)


if __name__ == "__main__":
    main()

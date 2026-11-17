"""Idea 1 ceiling: do the validation queries of one split form a spectral network whose edges
connect structurally related answers? (meta/ideas_plan.md)

    python scripts/network_ceiling.py --split nplib_holdout \
        --out artifacts/network/nplib_pairs.parquet

One spectrum per query structure (preferred adduct [M+H]+ / [M-H]-), pairwise modified cosine
(shift = neutral-mass difference) within the same ion mode and |Δmass| <= 200 Da, Tanimoto between
the two answers, and whether the mass difference matches a known biotransformation (or is zero:
isomers). Reports the share of queries with a spectral neighbour whose answer is a structural
relative, i.e. the most propagation could ever reach on this bed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as G

from casmi import io, splits
from casmi.candidates.analog import modified_cosine
from casmi.candidates.generate import matching_transforms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="nplib_holdout")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--rows-cache", default="artifacts/rows_cache.parquet")
    ap.add_argument("--split-dir", default="artifacts/splits")
    ap.add_argument("--library", default="artifacts/library")
    ap.add_argument("--db", default="artifacts/db/candidates.parquet")
    ap.add_argument("--max-delta", type=float, default=200.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t0 = time.time()

    assign = pd.read_parquet(Path(args.split_dir) / "row_assign.parquet")
    code = splits.SPLIT_CODES[args.split]
    qrows = np.flatnonzero(assign.is_query.to_numpy() & (assign.split.to_numpy() == code))
    cols = ["ik14", "adduct", "ionization_mode", "mass", "normalized_smiles"]
    rc = pq.read_table(args.rows_cache, columns=cols).take(qrows).to_pandas()
    rc["row"] = qrows
    pref = {"[M+H]+": 0, "[M-H]-": 1}
    rc["pref"] = rc.adduct.map(pref).fillna(9)
    one = (
        rc.sort_values(["ik14", "pref"], kind="stable")
        .drop_duplicates("ik14")
        .reset_index(drop=True)
    )
    print(f"{args.split}: {len(one)} query structures ({len(qrows)} query rows)", flush=True)

    pcfg = io.PreprocessConfig(
        **json.loads((Path(args.library) / "config.json").read_text())["preprocess"]
    )
    peaks = io.read_rows(
        args.train, one.row.to_numpy(), ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]
    )
    spectra = [
        io.preprocess(m, i, p, pcfg)
        for m, i, p in zip(
            peaks.ms2_mzs, peaks.ms2_normalized_intensities, peaks.precursor_mz, strict=True
        )
    ]
    gen = G.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in one.normalized_smiles]
    mass = one.mass.to_numpy()
    mode = one.ionization_mode.to_numpy()
    print(f"peaks + fingerprints in {time.time() - t0:.0f}s", flush=True)

    recs = []
    n = len(one)
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        for j in range(i + 1, n):
            if mode[i] != mode[j]:
                continue
            delta = mass[i] - mass[j]
            if abs(delta) > args.max_delta:
                continue
            cos = modified_cosine(*spectra[i], *spectra[j], shift=delta)
            if cos < 0.2:
                continue
            tr = matching_transforms(delta, 0.01) or matching_transforms(-delta, 0.01)
            recs.append((i, j, cos, sims[j], delta, abs(delta) < 0.01, bool(tr)))
    pairs = pd.DataFrame(recs, columns=["i", "j", "cos", "tan", "delta", "isomer", "transform"])
    print(f"{len(pairs)} pairs with modified cosine >= 0.2 in {time.time() - t0:.0f}s", flush=True)

    # documented answers (PubChem literature or COCONUT) via the library's standard ik14s
    st = pd.read_parquet(Path(args.library) / "structures.parquet")
    std_of = st.groupby("ik14").std_ik14.agg(set).to_dict()
    stds = sorted({s for k in one.ik14 for s in std_of.get(k, [])})
    t = pq.read_table(
        args.db, columns=["ik14", "n_pmid", "in_coconut"], filters=[("ik14", "in", stds)]
    ).to_pandas()
    doc = set(t.ik14[(t.n_pmid > 0) | t.in_coconut])
    documented = one.ik14.map(lambda k: any(s in doc for s in std_of.get(k, []))).to_numpy()

    def best(mask, col):
        b = np.zeros(n)
        sub = pairs[mask]
        for i, j, v in zip(sub.i, sub.j, sub[col], strict=True):
            b[i] = max(b[i], v)
            b[j] = max(b[j], v)
        return b

    for cos_min in (0.3, 0.5, 0.7):
        m = pairs.cos >= cos_min
        rel = best(m & (pairs.tan >= 0.6), "tan") >= 0.6
        rel_tr = best(m & (pairs.tan >= 0.6) & (pairs["transform"] | pairs["isomer"]), "tan") >= 0.6
        anyn = best(m, "cos") > 0
        print(
            f"cos >= {cos_min}: with a spectral neighbour {anyn.mean():.2f}; neighbour's answer"
            f" a relative (Tanimoto >= 0.6) {rel.mean():.2f} (documented queries:"
            f" {rel[documented].mean():.2f}); same with a biotransformation / isomer mass"
            f" shift {rel_tr.mean():.2f}"
        )
    fake = pairs[(pairs.cos >= 0.5) & (pairs.tan < 0.3)]
    print(
        f"false edges: {len(fake)} of {int((pairs.cos >= 0.5).sum())} pairs with cos >= 0.5 have"
        " Tanimoto < 0.3"
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pairs.assign(
            ik_i=one.ik14.to_numpy()[pairs.i], ik_j=one.ik14.to_numpy()[pairs.j]
        ).to_parquet(args.out, index=False)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()

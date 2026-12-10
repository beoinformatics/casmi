"""Is the Tally plateau a representation floor? (user question, 9 Dec)

For each paired-gate query, take the rival (same formula, Dcut window) that Tally scores highest.
Where the rival outranks the truth, compare what each explains in the query's spectra (top-32
peaks, 20 ppm, pieces +- kH): the intensity only the truth explains ("truth-only evidence") and
the intensity only the rival explains. A loss with (almost) no truth-only evidence cannot be fixed
by any judge that sees mass matches only; a loss with clear truth-only evidence is a model error.

    python scripts/frag_indistinguishable.py --scores artifacts/models/sheetnet_tl4/model_gate4000_scores.parquet
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, "scripts")
from frag_measurements import match, ph  # noqa: E402

from casmi import chem  # noqa: E402
from casmi.bondtable import BarrierTable  # noqa: E402
from casmi.candidates.library import SpectralLibrary  # noqa: E402
from casmi.sheets import M_H_ATOM, sheet3  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="artifacts/models/sheetnet_tl4/model_gate4000_scores.parquet")
    ap.add_argument("--ks", default="-1,0,1,2,3", help="comb shifts used for 'explains' (the model's)")
    ap.add_argument("--max-peaks", type=int, default=32, help="strongest peaks kept (0 = all)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ks = tuple(int(x) for x in a.ks.split(","))
    t0 = time.time()
    sc = pd.read_parquet(a.scores)
    qr = pd.read_parquet("build/query_rows_paired.parquet").set_index("qid")
    pairs = []
    for q, g in sc.groupby("qid", sort=False):
        t = g[g.is_answer]
        r = g[~g.is_answer & np.isfinite(g.sheet)]
        if len(t) != 1 or len(r) == 0 or q not in qr.index:
            continue
        top = r.loc[r.sheet.idxmax()]
        pairs.append({"qid": q, "split": g.split.iloc[0], "truth": t.ik14.iloc[0], "rival": top.ik14,
                      "truth_score": float(t.sheet.iloc[0]), "rival_score": float(top.sheet),
                      "n_rivals": len(r)})  # fmt: skip
    pairs = pd.DataFrame(pairs)
    need = sorted(set(pairs.truth) | set(pairs.rival))
    smi = dict(pq.read_table("artifacts/db/candidates.parquet", columns=["ik14", "smiles"],
                             filters=[("ik14", "in", need)]).to_pandas().itertuples(index=False))  # fmt: skip
    lib = SpectralLibrary("artifacts/library")
    bar = BarrierTable("artifacts/models/physics_v1/bond_barriers")
    cache: dict = {}

    def pieces_of(k):
        if k not in cache:
            m = Chem.MolFromSmiles(smi.get(k, ""))
            sh = sheet3(m, bar) if m is not None else None
            cache[k] = None if sh is None else np.asarray(sh.mass, float)
        return cache[k]

    def explains(n, p):
        return match(n, p) | match(n, ph(p, [k for k in ks if k != 0]))

    rows = []
    for i, pr in pairs.iterrows():
        pt, prv = pieces_of(pr.truth), pieces_of(pr.rival)
        if pt is None or prv is None:
            continue
        acc = {"truth_only": [], "rival_only": [], "both": [], "truth_only_top5": [], "n_truth_only_peaks": []}
        for row, ad in zip(qr.rows[pr.qid], qr.adducts[pr.qid], strict=True):
            mz, it = lib.spectrum(int(row))
            pmz = float(lib.meta.precursor_mz.iat[int(row)])
            keep = mz < pmz - 1.5
            mz, it = mz[keep], it[keep]
            if len(it) == 0:
                continue
            if a.max_peaks and len(it) > a.max_peaks:
                top = np.argpartition(-it, a.max_peaks - 1)[: a.max_peaks]
                mz, it = mz[top], it[top]
            it = it / it.max()
            n = mz - (pmz - chem.neutral_mass(pmz, str(ad)))
            mt, mr = explains(n, pt), explains(n, prv)
            tot = it.sum()
            top5 = np.argsort(-it)[:5]
            acc["truth_only"].append(it[mt & ~mr].sum() / tot)
            acc["rival_only"].append(it[mr & ~mt].sum() / tot)
            acc["both"].append(it[mt & mr].sum() / tot)
            acc["truth_only_top5"].append((mt & ~mr)[top5].mean())
            acc["n_truth_only_peaks"].append(int((mt & ~mr).sum()))
        if not acc["both"]:
            continue
        rows.append({**pr.to_dict(), "lost": pr.rival_score > pr.truth_score,
                     **{k: float(np.mean(v)) for k, v in acc.items()}})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pairs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(f"build/frag_indistinguishable{a.tag}.parquet")
    print(f"\nqueries {len(d)}; Tally's top rival outranks the truth in {d.lost.mean():.1%} "
          f"(by split: " + ", ".join(f"{s} {v:.1%}" for s, v in d.groupby('split').lost.mean().items()) + ")")
    print("\nintensity shares (% of the spectrum's intensity, mean over the query's spectra); higher truth-only = more "
          "evidence a better judge could use:")
    g = d.groupby(["split", "lost"])[["truth_only", "rival_only", "both", "truth_only_top5", "n_truth_only_peaks"]].mean()
    g.loc[("all", False), :] = d[~d.lost][["truth_only", "rival_only", "both", "truth_only_top5", "n_truth_only_peaks"]].mean()
    g.loc[("all", True), :] = d[d.lost][["truth_only", "rival_only", "both", "truth_only_top5", "n_truth_only_peaks"]].mean()
    g[["truth_only", "rival_only", "both", "truth_only_top5"]] *= 100
    print(g.round(2).to_string())
    L = d[d.lost]
    print("\nlosses by truth-only evidence (share of intensity only the truth explains):")
    bins = pd.cut(L.truth_only, [-1e-9, 0.02, 0.05, 0.10, 0.20, 1.0], labels=["<= 2 % (indistinguishable)", "2-5 %", "5-10 %", "10-20 %", "> 20 %"])
    print((bins.value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    print("\nsame, where the rival ALSO has no unique evidence (rival_only <= 2 %): "
          f"{((L.truth_only <= 0.02) & (L.rival_only <= 0.02)).mean():.1%} of losses are mutual ties on mass matching")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""Public stack (012) vs ours (026r) on np-h c1, molecule by molecule (29 Nov, diagnostic).

Inputs: the public stack's submission on np-h c1 (kernel casmi26-ref488-nph; train without the
query spectra and their copies) and 026r's np-h c1 list with its per-molecule diagnostics
(build/np_h_out/026r: best library cosine, hits, window size). Strata as the LB probes: negative
(any negative spectrum), strong positive (best library cosine >= 0.825, our library), weak positive.
Caveat: the public models were trained on all of train (including these structures), so a public
advantage on weak / class-2-like molecules can be leakage; library-driven differences are the
interpretable part.

Metrics: reciprocal rank MRR@25 (higher better), per stratum and split; win / loss lists.

    python scripts/ref_vs_ours.py --ref build/out_ref488_nph_v2/submission.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from casmi import metric


def rr_of(sub: pd.DataFrame, ans: pd.DataFrame) -> pd.Series:
    sub = sub[sub.molecule_id.isin(set(ans.molecule_id))]
    r = metric.reciprocal_ranks(ans[["molecule_id", "smiles"]], sub[["molecule_id", "smiles"]])
    return ans.molecule_id.map(r).fillna(0.0).set_axis(ans.molecule_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="build/out_ref488_nph_v2/submission.csv")
    ap.add_argument("--ours", default="build/np_h_out/026r/nph_026r_c1.csv")
    ap.add_argument("--diag", default="build/np_h_out/026r/diagnostics.csv")
    a = ap.parse_args()
    ans = pd.read_csv("artifacts/np_h/answers.csv")
    t = pd.read_parquet("artifacts/np_h/test.parquet", columns=["molecule_id", "ionization_mode",
                                                                  "adduct"])  # fmt: skip
    neg = t.groupby("molecule_id").ionization_mode.apply(
        lambda x: (x.astype(str) == "negative").any())  # fmt: skip
    dg = pd.read_csv(a.diag).drop_duplicates("molecule_id", keep="last").set_index("molecule_id")
    d = ans.set_index("molecule_id")[["split", "ik14", "smiles"]].copy()
    d["ref"] = rr_of(pd.read_csv(a.ref), ans)
    d["ours"] = rr_of(pd.read_csv(a.ours), ans)
    d["neg"] = neg.reindex(d.index).fillna(False)
    d["best_cos"] = dg.best_cos.reindex(d.index)
    d["n_window"] = dg.n_window.reindex(d.index)
    d["stratum"] = np.where(d.neg, "negative", np.where(d.best_cos >= 0.825, "strong positive",
                                                         "weak positive"))  # fmt: skip
    print(f"{len(d)} np-h c1 molecules; MRR@25 (higher better)")
    t1 = d.groupby(["stratum"]).agg(n=("ref", "size"), public=("ref", "mean"),
                                    ours=("ours", "mean"))  # fmt: skip
    t1["public - ours"] = t1.public - t1.ours
    print(t1.round(3).to_string(), "\n")
    t2 = d.groupby(["split", "stratum"]).agg(n=("ref", "size"), public=("ref", "mean"),
                                             ours=("ours", "mean"))  # fmt: skip
    t2["public - ours"] = t2.public - t2.ours
    print(t2.round(3).to_string(), "\n")
    d["delta"] = d.ref - d.ours
    for name, sel in (("public rank 1, ours not", (d.ref == 1) & (d.ours < 1)),
                      ("ours rank 1, public not", (d.ours == 1) & (d.ref < 1))):  # fmt: skip
        g = d[sel]
        print(f"{name}: {len(g)} molecules; by stratum {g.stratum.value_counts().to_dict()}; "
              f"median best library cosine {g.best_cos.median():.2f}")  # fmt: skip
    d.to_csv("build/ref_vs_ours_np_h_c1.csv")
    print("\nper molecule -> build/ref_vs_ours_np_h_c1.csv")


if __name__ == "__main__":
    main()

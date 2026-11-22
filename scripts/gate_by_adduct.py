"""Within-formula MRR and truth cosine of two curve-gate parquets, split by whether a query has
a spectrum with a two-carrier adduct (Na+/K+/Cl-; adduct from precursor vs neutral mass).

  python scripts/gate_by_adduct.py build/gate_w256_ep9.parquet build/gate_adduct_ep9.parquet
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.chem import adduct_from_mass

TWO = {"[M+Na]+", "[M+K]+", "[M+Cl]-"}


def main() -> None:
    files = sys.argv[1:]
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    grp = {}
    for q, (sp, cl) in Q.items():
        m = Descriptors.ExactMolWt(Chem.MolFromSmiles(cl[0][1]))
        ads = {adduct_from_mass(s[2], m) for s in sp}
        grp[q] = "has Na+/K+/Cl- spectra" if ads & TWO else "no Na+/K+/Cl- spectra"
    w = pd.read_parquet(
        "artifacts/cmp/count_var.parquet", columns=["qid", "split", "ik14", "is_answer"]
    )

    def rr(x, k):
        s = np.nan_to_num(x[k].to_numpy(float), nan=-1e9)
        a = x.is_answer.to_numpy()
        return 1 / (1 + (s > s[a].max()).sum())

    rows = []
    for f in files:
        d = pd.read_parquet(f).merge(w, on=["qid", "ik14"])
        d = d[~d.skipped.astype(bool)]
        d = d[d.groupby("qid").is_answer.transform("any")]
        d["grp"] = d.qid.map(grp)
        for (sp_, g_), x in d.groupby(["split", "grp"]):
            for k in ("curve", "curve_ll"):
                mrr = np.mean([rr(y, k) for _, y in x.groupby("qid")])
                cos = x[x.is_answer].groupby("qid").curve.first().median()
                rows.append((f.split("/")[-1], sp_, g_, k, x.qid.nunique(), mrr, cos))
    r = pd.DataFrame(rows, columns=["gate", "split", "queries", "score", "n", "MRR", "truth_cos"])
    print(
        r.pivot_table(index=["split", "queries", "score", "n"], columns="gate", values="MRR")
        .round(3)
        .to_string()
    )
    print()
    print(
        r[r.score == "curve"]
        .pivot_table(index=["split", "queries", "n"], columns="gate", values="truth_cos")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()

"""Stage-1 check of casmi.formula_words on the gate's true structures (meta/plan_formula_words.md):
coverage of the top-3 peak intensity, alternatives per explained peak, vocabulary size, speed.

    python scripts/check_formula_words.py
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.chem import adduct_from_mass  # noqa: E402
from casmi.formula_words import LOW, annotate, vocabulary  # noqa: E402
from casmi.io import low_precision  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    ans = pd.read_parquet("artifacts/cmp/count_var.parquet", columns=["qid", "ik14", "is_answer"])
    truth = ans[ans.is_answer].drop_duplicates("qid").set_index("qid").ik14
    rows, voc, t_voc = [], [], []
    for qid, ik in truth.items():
        smi = dict(Q[qid][1]).get(ik)
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        s, mw = CalcMolFormula(m), Descriptors.ExactMolWt(m)
        for mz, it, prec, _sign, _ce in Q[qid][0]:
            mz, it = np.asarray(mz, float), np.asarray(it, float)
            ad = adduct_from_mass(prec, mw) if len(mz) and not low_precision(mz) else None
            ok = (mz >= LOW) & (mz < prec - 0.5) & (it > 0)
            if ad is None or ok.sum() < 3:
                continue
            t0 = time.time()
            v = vocabulary(s, prec, ad)
            t_voc.append(time.time() - t0)
            voc.append({"mw": mw, "words": len(v), "pairs": int((v.hmax - v.hmin + 1).sum())})
            fm, fi = mz[ok], it[ok] ** 2
            q = fi / fi.sum()
            top = np.argsort(-q)[:3]
            a = annotate(v, fm[top])
            for j, i in enumerate(top):
                rows.append({"mz": fm[i], "w": q[i], "n": int(a.n_alt[j])})
    r, vv = pd.DataFrame(rows), pd.DataFrame(voc)
    print(
        f"{len(vv)} spectra; vocabulary {np.mean(t_voc) * 1000:.1f} ms mean, "
        f"max {np.max(t_voc) * 1000:.0f} ms"
    )
    print(
        f"top-3 intensity explained: {(r.w * (r.n > 0)).sum() / r.w.sum():.3f} "
        "(casmi/annotate: 0.909)"
    )
    e = r[r.n > 0]
    print(f"explained peaks with exactly one (word, H): {(e.n == 1).mean():.3f}")
    print(
        pd.crosstab(
            pd.cut(e.mz, [0, 150, 300, 500, 2000]), e.n.clip(upper=4), normalize="index"
        ).round(2)
    )
    print(
        f"words per spectrum: median {vv.words.median():.0f}, "
        f"p90 {vv.words.quantile(0.9):.0f}, max {vv.words.max()}"
    )
    print(f"(word, H) pairs: median {vv.pairs.median():.0f}, p90 {vv.pairs.quantile(0.9):.0f}")


if __name__ == "__main__":
    main()

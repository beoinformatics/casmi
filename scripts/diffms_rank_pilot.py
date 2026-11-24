"""DiffMS pilot: hard plausibility filter, then ranking by FW and LP (user, 2026-11-24).

Per pilot query: formula-correct distinct DiffMS samples -> keep P(natural OR synthesizable) >=
--threshold (global scale, artifacts/cmp/plausibility_scale.json) -> score each with the
formula-word model (per-spectrum instrument, as on the gate) and Learned Physics w256 -> rank by
FW, LP and the z-sum FW + LP. Spectra: the gate's query cache.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, RDConfig
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer  # noqa: E402
import sascorer  # noqa: E402

from casmi.chem import inchikey14  # noqa: E402
from casmi.formula_word_scorer import FormulaWordScorer  # noqa: E402
from casmi.learned_physics import LearnedPhysicsScorer  # noqa: E402
from casmi.models.featurize import INSTRUMENTS  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default="artifacts/diffms_pilot_out/ranked.parquet")
    a = ap.parse_args()
    t0 = time.time()
    g = json.load(open("artifacts/cmp/plausibility_scale.json"))

    def sig(v):
        return 1 / (1 + np.exp(-v))

    def plaus(m):
        n, s = npscorer.scoreMol(m, NPM), sascorer.calculateScore(m)
        return 1 - (1 - sig((n - g["mu_np"]) / g["sd_np"])) * (
            1 - sig(-(s - g["mu_sa"]) / g["sd_sa"])
        )

    NPM = npscorer.readNPModel()
    q = pd.read_csv("data/external/diffms_pilot/queries.tsv", sep="\t")
    s = pd.read_csv("artifacts/diffms_pilot_out/samples.tsv", sep="\t")
    Q = pickle.load(open("artifacts/cmp/count_queries.pkl", "rb"))
    inst = pickle.load(open("artifacts/cmp/count_query_instruments.pkl", "rb"))
    db = (
        pq.read_table(
            "artifacts/db/candidates.parquet",
            columns=["ik14", "smiles"],
            filters=[("ik14", "in", list(q.ik14))],
        )
        .to_pandas()
        .drop_duplicates("ik14")
        .set_index("ik14")
        .smiles
    )
    fw = FormulaWordScorer("artifacts/models/formulaword_v1/model.pt", threads=4)
    lp = LearnedPhysicsScorer(
        "artifacts/models/learned_physics_w256/model.pt",
        "artifacts/models/physics_v1/bond_barriers",
        "artifacts/models/physics_v1/bond_table_x.parquet",
        variants="artifacts/models/physics_v1/variants.json",
    )
    rows = []
    for i, r in enumerate(q.itertuples(), 1):
        tm = Chem.MolFromSmiles(db[r.ik14])
        tf, tfp = CalcMolFormula(tm), AllChem.GetMorganFingerprintAsBitVect(tm, 2, 2048)
        spectra = Q[r.qid][0]
        fams = inst.get(r.qid) or ["other"] * len(spectra)
        seen = set()
        for smi in s[s.spec == r.spec].smiles.dropna():
            m = Chem.MolFromSmiles(smi)
            if m is None or CalcMolFormula(m) != tf:
                continue
            k = inchikey14(Chem.MolToSmiles(m))
            if k in seen:
                continue
            seen.add(k)
            p = plaus(m)
            rec = dict(spec=r.spec, qid=r.qid, split=r.split, unseen=r.unseen, ik14=k,
                       smiles=Chem.MolToSmiles(m), truth=k == r.ik14, P=p,
                       tanimoto=DataStructs.TanimotoSimilarity(
                           tfp, AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)),
                       FW=np.nan, LP=np.nan)  # fmt: skip
            if p >= a.threshold:
                per = []
                for sp_, fam in zip(spectra, fams, strict=True):
                    fw.code = INSTRUMENTS.index(fam if fam in INSTRUMENTS else "other")
                    per.append(fw.score(rec["smiles"], [sp_]))
                rec["FW"] = float(np.nanmean(per)) if np.isfinite(per).any() else np.nan
                rec["LP"] = lp.score(rec["smiles"], spectra)
            rows.append(rec)
        print(f"{i}/{len(q)} queries, {len(rows)} samples, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

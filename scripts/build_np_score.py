"""NP-likeness (RDKit Contrib NP_Score, Ertl et al.) for every library structure ->
artifacts/library/np_score.parquet (ik14, np_score). Used to weight SheetNet training toward
natural-product-like chemistry (--np-weight)."""

import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer  # noqa: E402

RDLogger.DisableLog("rdApp.*")
model = npscorer.readNPModel()
st = pd.read_parquet("artifacts/library/structures.parquet", columns=["ik14", "smiles"])
out = []
for i, smi in enumerate(st.smiles):
    m = Chem.MolFromSmiles(smi)
    out.append(npscorer.scoreMol(m, model) if m is not None else float("nan"))
    if (i + 1) % 50000 == 0:
        print(f"{i + 1}/{len(st)}", flush=True)
st["np_score"] = out
st[["ik14", "np_score"]].to_parquet("artifacts/library/np_score.parquet")
print(st.np_score.describe())

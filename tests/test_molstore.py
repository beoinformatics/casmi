import numpy as np
import pandas as pd

from casmi.models import molstore
from casmi.models.peakatom import mol_tensors


def test_store_roundtrip(tmp_path):
    smiles = ["CCOC(=O)c1ccccc1", "OCC1OC(O)C(O)C1O", "not a smiles", "C[N+](C)(C)CC(=O)[O-]"]
    db = tmp_path / "db.parquet"
    pd.DataFrame({"smiles": smiles}).to_parquet(db)
    molstore.CHUNK = 3  # two chunks
    molstore.build(str(db), str(tmp_path / "ms"), workers=1)
    st = molstore.MolStore(str(tmp_path / "ms"))
    for i, s in enumerate(smiles):
        a, b = st.get(i), mol_tensors(s)
        assert (a is None) == (b is None)
        if a is not None:
            assert all(np.array_equal(a[k], b[k]) for k in ("x", "edges", "mem", "depth"))
            assert np.allclose(a["mass"], b["mass"], atol=1e-4)

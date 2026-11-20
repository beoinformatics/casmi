import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi import chem
from casmi.pipeline import LAST_RESORT, fallback_mass, fill_nearest


class FakeDB:
    def __init__(self, smiles):
        ms = [ExactMolWt(Chem.MolFromSmiles(s)) for s in smiles]
        o = np.argsort(ms)
        self.smiles, self.mass = np.array(smiles)[o], np.array(ms)[o]
        self.keep = np.zeros(len(smiles), bool)  # a restriction that would hide everything

    def __len__(self):
        return len(self.mass)

    def rows(self, lo, hi):
        df = pd.DataFrame({"smiles": self.smiles[lo:hi], "mass": self.mass[lo:hi]})
        return df if self.keep is None else df[self.keep[lo:hi]]


def test_fill_nearest_ignores_restriction_and_distance():
    db = FakeDB(["CCO", "CCCO", "CCCCO", "c1ccccc1", "CC(=O)O", "OCC(O)CO"])
    out, seen = ["CCO"], {chem.inchikey14("CCO")}
    n = fill_nearest(db, 60.0, out, seen, n_want=4, width=1)
    assert n == 3 and len(out) == 4 and out[0] == "CCO"
    assert len({chem.inchikey14(s) for s in out}) == 4  # no duplicate structures
    assert out[1] in ("CC(=O)O", "CCCO")  # nearest to 60 Da first (60.02 / 60.06)
    assert db.keep is not None  # restriction restored
    out2 = []
    assert fill_nearest(db, 1e4, out2, set(), n_want=25) == 6  # whole DB, far away, no crash


def test_fallback_mass_and_last_resort():
    assert abs(fallback_mass([195.0877], ["[M+H]+"]) - 194.0804) < 1e-3
    assert abs(fallback_mass([193.0731], ["[M+weird]-"]) - 194.0804) < 1e-3  # unparsable adduct
    assert chem.inchikey14(LAST_RESORT) == "RYYVLZVUVIJVGH"  # caffeine

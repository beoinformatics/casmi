"""FusionFeaturizer with analog features and analog-derived candidates, on fakes (no data)."""

import numpy as np
import pandas as pd
import torch

from casmi import chem
from casmi.candidates.analog import AnalogConfig
from casmi.fusion import FEATURES, FusionConfig, FusionFeaturizer
from casmi.models import featurize as F

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
ISORHAMNETIN = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O"
DECOY = "COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O)cc1O"  # another methyl-quercetin isomer
DB_COLS = [
    "ik14",
    "smiles",
    "formula",
    "mass",
    "n_cids",
    "n_pmid",
    "n_syn",
    "in_pubchem",
    "in_coconut",
    "in_train",
    "coconut_np",
    "dep_spectral",
]


class _Lib:
    def score_structures(self, *a, **k):
        return pd.Series(dtype=float)


class _DB:
    def __init__(self, smiles):
        rows = []
        for i, s in enumerate(smiles):
            rows.append(
                {
                    "ik14": f"STD{i}",
                    "smiles": s,
                    "formula": chem.formula(s),
                    "mass": chem.monoisotopic_mass(s),
                    "n_cids": 1,
                    "n_pmid": 3,
                    "n_syn": 2,
                    "in_pubchem": True,
                    "in_coconut": False,
                    "in_train": False,
                    "coconut_np": 1.0,
                    "dep_spectral": 0,
                }
            )
        self.df = pd.DataFrame(rows, columns=DB_COLS)

    def query(self, m, ppm=10.0):
        return self.df


class _Base:
    def __init__(self, db, smiles_of):
        self.db, self.lib, self.smiles_of = db, _Lib(), smiles_of
        self.std_of = {}
        self.exclude_std, self.mask_spectral_std = set(), set()


class _Model:
    def mol(self, bits):  # a fixed random projection: deterministic, shape-correct
        g = torch.Generator().manual_seed(0)
        w = torch.randn(bits.shape[1], 8, generator=g)
        return torch.nn.functional.normalize(bits @ w, dim=1)


class _Learned:
    def __init__(self, base, fp):
        self.base, self.fp, self.model, self.device = base, fp, _Model(), torch.device("cpu")
        self.fwd = None

    def embed_spectra(self, spectra, *a):
        return torch.nn.functional.normalize(torch.ones(len(spectra), 8), dim=1)


class _Analog:
    """Returns quercetin as the one strong analog (14 Da below the query)."""

    def __init__(self):
        self.cfg = AnalogConfig()
        self.mass_of_ik = {"QUERC": chem.monoisotopic_mass(QUERCETIN)}

    def analogs(self, spectra, precursor_mz, modes, mass, lib=None, **kw):
        return pd.Series({"QUERC": 0.85})


def _featurizer(generate: bool):
    db = _DB([DECOY])  # the window holds only a wrong isomer
    fp = np.stack([F.fingerprint(s) for s in db.df.smiles])
    base = _Base(db, {"QUERC": QUERCETIN})
    cfg = FusionConfig(generate=generate)
    return FusionFeaturizer(_Learned(base, fp), cfg, analog=_Analog())


def _query():
    m = chem.monoisotopic_mass(ISORHAMNETIN)
    spectra = [(np.array([153.02, 303.05]), np.array([1.0, 0.5], np.float32))]
    return [m + 1.007276], ["[M+H]+"], spectra, ["positive"], [30.0], ["qtof"]


def test_generated_candidates_join_the_window_with_features():
    cand = _featurizer(generate=True).candidates(*_query())
    assert list(cand.columns[:2]) == ["ik14", "smiles"]
    assert set(FEATURES) <= set(cand.columns)
    gen = cand[cand.an_generated == 1]
    assert len(gen) >= 1 and (gen.index < 0).all()
    assert chem.inchikey14(ISORHAMNETIN) in set(gen.ik14)  # the answer was generated
    assert (cand.loc[cand.an_generated == 0].index >= 0).all()
    assert np.isfinite(cand.sim_mean).all()  # fingerprints computed for generated rows
    assert (cand.an_vote > 0).all() and cand.q_an_n.iloc[0] == 1
    assert (gen.log_n_pmid == 0).all()  # no documentation for generated structures


def test_without_generation_the_window_is_unchanged():
    cand = _featurizer(generate=False).candidates(*_query())
    assert len(cand) == 1 and (cand.an_generated == 0).all() and (cand.index >= 0).all()

"""Analog-derived candidate generation and the exact modified cosine (no data needed)."""

import numpy as np
import pandas as pd
from rdkit import Chem

from casmi import chem
from casmi.candidates.analog import modified_cosine
from casmi.candidates.generate import (
    TRANSFORMS,
    GenerateConfig,
    apply_transform,
    generate_candidates,
    matching_transforms,
)
from casmi.candidates.library import cosine_greedy

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
ISORHAMNETIN = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O"  # 3'-O-methylquercetin


def test_transform_deltas_match_their_reactions():
    # every "+X" transform applied to quercetin changes the exact mass by its stated delta
    mol = Chem.MolFromSmiles(QUERCETIN)
    m0 = chem.monoisotopic_mass(mol)
    checked = 0
    for name, (delta, _) in TRANSFORMS.items():
        prods = apply_transform(mol, name, 5)
        for p in prods:
            assert abs(chem.monoisotopic_mass(p) - m0 - delta) < 1e-3, name
            checked += 1
    assert checked > 10


def test_methylation_of_quercetin_yields_isorhamnetin():
    qm = chem.monoisotopic_mass(QUERCETIN)
    target = chem.inchikey14(ISORHAMNETIN)
    gen = generate_candidates([QUERCETIN], [0.9], [qm], qm + 14.015650)
    assert target in set(gen.ik14)
    assert (gen.an_shift == "+CH2 (methylation)").all()
    assert gen.ik14.is_unique
    assert np.all(np.abs(gen.mass - (qm + 14.015650)) < 0.002)


def test_glycoside_hydrolysis_recovers_the_aglycone():
    glucoside = "OCC1OC(Oc2cc(O)c3c(=O)cc(-c4ccc(O)cc4)oc3c2)C(O)C(O)C1O"  # apigenin 7-glucoside
    apigenin = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    gm = chem.monoisotopic_mass(glucoside)
    am = chem.monoisotopic_mass(apigenin)
    assert matching_transforms(am - gm, 0.01) == ["-C6H10O5 (dehexosylation)"]
    gen = generate_candidates([glucoside], [0.8], [gm], am)
    assert chem.inchikey14(apigenin) in set(gen.ik14)


def test_weak_or_unmatched_analogs_generate_nothing():
    qm = chem.monoisotopic_mass(QUERCETIN)
    assert generate_candidates([QUERCETIN], [0.2], [qm], qm + 14.01565).empty  # below min_sim
    assert generate_candidates([QUERCETIN], [0.9], [qm], qm + 7.0).empty  # no such shift
    cfg = GenerateConfig(min_sim=0.1)
    assert not generate_candidates([QUERCETIN], [0.2], [qm], qm + 14.01565, cfg).empty
    assert isinstance(generate_candidates([], [], [], 300.0), pd.DataFrame)


def test_modified_cosine_matches_shifted_peaks():
    mz = np.array([100.0, 150.0, 200.0, 250.0])
    it = np.array([1.0, 0.5, 0.8, 0.3], np.float32)
    mz2 = np.array([100.0, 150.0, 242.0, 292.0])  # two fragments carry a +42 modification
    assert cosine_greedy(mz, it, mz2, it) < 0.7
    assert abs(modified_cosine(mz, it, mz2, it, shift=-42.0) - 1.0) < 1e-6
    assert abs(modified_cosine(mz, it, mz, it, shift=0.0) - 1.0) < 1e-6
    assert modified_cosine(mz, it, np.array([]), np.array([]), 1.0) == 0.0

import pytest

from casmi import chem

# Reference offsets from AGENTS.md (ion m/z = M + offset, z = 1).
AGENTS_OFFSETS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998203,
    "[M+Cl]-": 34.969402,
}


@pytest.mark.parametrize("adduct,offset", AGENTS_OFFSETS.items())
def test_offsets_match_agents_table(adduct, offset):
    assert chem.parse_adduct(adduct).offset == pytest.approx(offset, abs=5e-6)


def test_all_test_adducts_covered():
    assert set(chem.TEST_ADDUCTS) == set(AGENTS_OFFSETS)


@pytest.mark.parametrize("adduct", ["[M+H]+", "[2M+Na]+", "[M+2H]2+", "[M+Cl]-", "[2M-H]-"])
def test_roundtrip(adduct):
    m = 345.123456
    assert chem.neutral_mass(chem.ion_mz(m, adduct), adduct) == pytest.approx(m, abs=1e-9)


def test_multimer_and_multiply_charged():
    m = 300.0
    h = chem.parse_adduct("[M+H]+").offset
    assert chem.ion_mz(m, "[2M+H]+") == pytest.approx(2 * m + h)
    assert chem.ion_mz(m, "[M+2H]2+") == pytest.approx((m + 2 * h) / 2)


@pytest.mark.parametrize("bad", ["M+H", "[M+H]", "[M+Xx]+", "[M+]+", ""])
def test_bad_adducts_raise(bad):
    with pytest.raises(ValueError):
        chem.parse_adduct(bad)


def test_inchikey14_invariances():
    # tautomers: 2-hydroxypyridine / 2-pyridone
    assert chem.inchikey14("Oc1ccccn1") == chem.inchikey14("O=c1cccc[nH]1")
    # stereo: L- vs D-alanine
    assert chem.inchikey14("C[C@H](N)C(=O)O") == chem.inchikey14("C[C@@H](N)C(=O)O")
    # spelling
    assert chem.inchikey14("OCC") == chem.inchikey14("CCO")
    assert len(chem.inchikey14("CCO")) == 14


@pytest.mark.parametrize("bad", ["not_a_smiles", None, "C1CC"])
def test_inchikey14_invalid(bad):
    assert chem.inchikey14(bad) is None


def test_inchikey14_empty_matches_official():
    # Official metric: MolFromSmiles("") is an empty mol -> InChIKey "" -> "" (falsy, never a hit).
    assert chem.inchikey14("") == ""


def test_mass_and_formula():
    assert chem.formula("CCO") == "C2H6O"
    assert chem.monoisotopic_mass("CCO") == pytest.approx(46.041865, abs=1e-5)

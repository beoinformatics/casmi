"""casmi.physics (pipeline scorer) must agree with scripts/count_model.py (gate harness)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ART = Path("artifacts/cleave")
pytestmark = pytest.mark.skipif(
    not (ART / "bond_barriers.parquet").exists(), reason="bond barriers not built"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

SMI = "COc1cc(C=CC(=O)OCC2OC(O)C(O)C(O)C2O)ccc1O"


def _spectrum():
    import count_model as cm

    cm._init(str(ART / "bond_table_x.parquet"), str(ART / "bond_barriers"))
    t = cm.frag_table(SMI, 2, 6000)
    tb = cm.at_x(t, 15.0)
    mz, wt = cm.sticks(tb, 1.0, cm.H_PEAKED, True, "bond")
    rng = np.random.default_rng(0)
    sel = rng.choice(len(mz), 40, replace=False)
    return cm, mz[sel], np.sqrt(wt[sel] * rng.uniform(0.2, 2.0, 40))


def test_physics_matches_count_model():
    from casmi.physics import PhysicsScorer

    cm, mz, it = _spectrum()
    prec, ce = 357.12, 40.0
    t = cm.frag_table(SMI, 2, 6000)
    tx = cm.at_energy(t, ce, prec)
    smz, swt = cm.sticks(tx, 1.0, cm.H_PEAKED, True, "bond")
    ref = cm.cos_score(
        mz[(mz >= 50) & (mz < prec - 0.5)], it[(mz >= 50) & (mz < prec - 0.5)], smz, swt, prec
    )
    ps = PhysicsScorer(str(ART / "bond_barriers"), str(ART / "bond_table_x.parquet"))
    got = ps.score(SMI, [(mz, it, prec, 1.0, ce)])
    assert got == pytest.approx(ref, rel=1e-9)
    # unknown CE -> pooled bond table, as cos_barrier does
    tb = cm.at_energy(t, np.nan, prec)
    smz, swt = cm.sticks(tb, 1.0, cm.H_PEAKED, True, "bond")
    ref2 = cm.cos_score(
        mz[(mz >= 50) & (mz < prec - 0.5)], it[(mz >= 50) & (mz < prec - 0.5)], smz, swt, prec
    )
    assert ps.score(SMI, [(mz, it, prec, 1.0, np.nan)]) == pytest.approx(ref2, rel=1e-9)


def test_physics_survival_matches():
    from casmi.physics import PhysicsScorer

    cm, mz, it = _spectrum()
    prec, ce = 357.12, 40.0
    t = cm.frag_table(SMI, 2, 6000)
    x = cm.energy_per_dof(ce, prec, cm.n_atoms_all(t[9]))
    tb = cm.at_x(t, x)
    w = tb[6] * cm.comp_survival(t, x, 0.5)
    smz, swt = cm.sticks((*tb[:6], w, w, *tb[8:]), 1.0, cm.H_PEAKED, True, "bond")
    ref = cm.cos_score(
        mz[(mz >= 50) & (mz < prec - 0.5)], it[(mz >= 50) & (mz < prec - 0.5)], smz, swt, prec
    )
    ps = PhysicsScorer(str(ART / "bond_barriers"), gamma=0.5)
    assert ps.score(SMI, [(mz, it, prec, 1.0, ce)]) == pytest.approx(ref, rel=1e-9)


@pytest.mark.skipif(not (ART / "variants.json").exists(), reason="variant table not built")
@pytest.mark.parametrize("prec_shift", [1.007276, 22.989218])  # [M+H]+ and [M+Na]+
def test_physics_variants_match(prec_shift):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from casmi.physics import PhysicsScorer

    cm, mz, it = _spectrum()
    cm._init(
        str(ART / "bond_table_x.parquet"),
        str(ART / "bond_barriers"),
        variants=str(ART / "variants.json"),
    )
    prec = Descriptors.ExactMolWt(Chem.MolFromSmiles(SMI)) + prec_shift
    ce = 40.0
    t = cm.frag_table(SMI, 2, 6000)
    tx = cm.at_energy(t, ce, prec)
    smz, swt = cm.sticks_var(tx, 1.0, tx[6], prec, "HAL")
    sel = (mz >= 50) & (mz < prec - 0.5)
    ref = cm.cos_score(mz[sel], it[sel], smz, swt, prec)
    ps = PhysicsScorer(
        str(ART / "bond_barriers"),
        str(ART / "bond_table_x.parquet"),
        variants=str(ART / "variants.json"),
    )
    assert ps.score(SMI, [(mz, it, prec, 1.0, ce)]) == pytest.approx(ref, rel=1e-9)

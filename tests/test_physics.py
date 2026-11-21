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


def test_frag_select_keeps_most_probable_and_matches_harness():
    """A small cap forces selection: the kept fragments are the most probable of the pool, and
    the harness (count_model --frag-select) and the pipeline keep the same set and score."""
    import count_model as cm
    from rdkit import Chem

    from casmi.bondtable import BarrierTable
    from casmi.fragment import FragmentConfig, enumerate_fragments, select_by_weight
    from casmi.physics import X_DEFAULT, PhysicsScorer

    bar = BarrierTable(str(ART / "bond_barriers"))
    m = Chem.MolFromSmiles(SMI)
    full = enumerate_fragments(m, FragmentConfig(max_depth=2, max_fragments=30000))
    p = bar.bond_p(m, X_DEFAULT)
    sel = select_by_weight(m, full, p, 50)
    assert len(sel.masses) == 51 and sel.depth[0] == 0

    def logw(fr):
        u = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()])
        v = np.array([b.GetEndAtomIdx() for b in m.GetBonds()])
        ins = np.zeros((len(fr.atoms), m.GetNumAtoms()), bool)
        for i, a in enumerate(fr.atoms):
            ins[i, list(a)] = True
        return (ins[:, u] ^ ins[:, v]) @ np.log(np.clip(p, 1e-4, 1 - 1e-4))

    kept, allw = logw(sel)[1:], logw(full)[full.depth > 0]
    assert kept.min() >= np.sort(allw)[::-1][49] - 1e-9  # the 50 most probable
    for i, j in enumerate(sel.partner):  # partners still point at the complementary half
        if j >= 0:
            assert sel.atoms[i] | sel.atoms[j] == sel.atoms[0]

    cm._init(str(ART / "bond_table_x.parquet"), str(ART / "bond_barriers"), select=True)
    try:
        t = cm.frag_table(SMI, 2, 50)
        _, mz, it = _spectrum()
        prec, ce = 357.12, 40.0
        tx = cm.at_energy(t, ce, prec)
        smz, swt = cm.sticks(tx, 1.0, cm.H_PEAKED, True, "bond")
        lo = (mz >= 50) & (mz < prec - 0.5)
        ref = cm.cos_score(mz[lo], it[lo], smz, swt, prec)
    finally:
        cm._SELECT = False
    ps = PhysicsScorer(
        str(ART / "bond_barriers"), str(ART / "bond_table_x.parquet"), max_frag=50, frag_select=True
    )
    assert len(ps.table(SMI).mass) == 50
    assert ps.score(SMI, [(mz, it, prec, 1.0, ce)]) == pytest.approx(ref, rel=1e-9)


def _profile_ckpt(path, bias):
    """A profile network whose output ignores its input: softmax(bias)."""
    import torch

    from casmi.models.peakprofile import Net

    net = Net()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.f[-1].bias.copy_(torch.tensor(bias, dtype=torch.float32))
    torch.save({"state": net.state_dict(), "nbits": 512, "hidden": 256}, path)
    return str(path)


def test_learned_shift_profile_is_optional_and_local(tmp_path):
    from casmi.physics import KS, PhysicsScorer

    _, mz, it = _spectrum()
    spec = [(mz, it, 357.12, 1.0, 40.0)]
    var = str(ART / "variants.json") if (ART / "variants.json").exists() else ""
    base = PhysicsScorer(str(ART / "bond_barriers"), variants=var)
    ck = _profile_ckpt(tmp_path / "p.pt", [0, 0, 0, 5, 0, 0, 0])  # all weight on k = 0
    off = PhysicsScorer(str(ART / "bond_barriers"), variants=var, profile=ck, profile_mix=0.0)
    on = PhysicsScorer(str(ART / "bond_barriers"), variants=var, profile=ck)
    s0 = base.score(SMI, spec)
    assert off.score(SMI, spec) == pytest.approx(s0, abs=1e-12)  # mix 0 = today's scorer
    assert on.score(SMI, spec) != pytest.approx(s0, abs=1e-6)
    # only fragments with an ion near an observed peak get the learned shares
    t = on.table(SMI)
    hp = on.shift_shares(t, SMI, None, 1.0, 357.12, mz, 15.0)
    hp0 = base.shift_shares(t, SMI, None, 1.0, 357.12, mz, 15.0)
    changed = ~np.isclose(hp, hp0).all(1)
    assert changed.any() and not changed.all()
    assert np.allclose(hp[changed].argmax(1), list(KS).index(0))
    assert np.allclose(hp.sum(1), 1.0)


def test_profile_cache_eviction_keeps_requested_rows(tmp_path):
    from casmi.models.peakprofile import ProfileModel

    pm = ProfileModel(_profile_ckpt(tmp_path / "p.pt", [0, 0, 0, 1, 0, 0, 0]), cache_size=2)
    names = ["[CH3]", "[CH2][OH]", "[CH3][O]", "[cH]1[cH][cH][c][cH][cH]1"]
    pm.profiles(names[:2], [1, 1], [1, 2], True, 1)
    out = pm.profiles(names, [1, 1, 1, 1], [1, 2, 2, 6], True, 1)  # 2 cached + 2 new > cache
    assert out.shape == (4, 7) and np.allclose(out.sum(1), 1.0)
    assert len(pm._prof) == 2


def test_fragcorr_beta_zero_is_todays_scorer(tmp_path):
    import json

    from casmi.physics import PhysicsScorer

    _, mz, it = _spectrum()
    spec = [(mz, it, 357.12, 1.0, 40.0)]
    np.save(tmp_path / "keys.npy", np.array([1, 2], np.int64))
    for n in ("o_any", "e_any"):
        np.save(tmp_path / f"{n}.npy", np.array([1.0, 1.0], np.float32))
    (tmp_path / "params.json").write_text(json.dumps({"a": {"any": {}}}))
    base = PhysicsScorer(str(ART / "bond_barriers"))
    off = PhysicsScorer(str(ART / "bond_barriers"), fragcorr=str(tmp_path), fragcorr_beta=0.0)
    on = PhysicsScorer(str(ART / "bond_barriers"), fragcorr=str(tmp_path))
    s0 = base.score(SMI, spec)
    assert off.score(SMI, spec) == pytest.approx(s0, abs=1e-12)
    assert on.score(SMI, spec) == pytest.approx(s0, abs=1e-9)  # no table hits: correction 1

from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.formula import M_H, M_PROTON
from casmi.models.merged import MergedConfig
from casmi.models.peakatom import (
    PeakAtomConfig,
    PeakAtomModel,
    collate_mols,
    dense_adj,
    mol_tensors,
)

MCFG = MergedConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, mol_hidden=64, d_emb=16, fp_bits=64)
PCFG = PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4)


def _torch(d):
    return {k: torch.from_numpy(v) for k, v in d.items()}


def test_mol_tensors_fragments_and_graph():
    m = mol_tensors("CCOC(=O)c1ccccc1")  # ethyl benzoate
    assert m is not None and m["mem"][0].all() and m["depth"][0] == 0  # intact molecule first
    assert abs(m["mass"][0] - 150.0681) < 1e-3
    assert np.all(m["depth"][1:] == 1) and len(m["edges"]) == 11
    halves = {round(x, 3) for x in m["mass"][1:]}
    assert {105.034, 77.039, 45.034} <= halves  # benzoyl, phenyl, ethoxy (own-H masses)
    adj = dense_adj(torch.from_numpy(collate_mols([m])["edges"]), m["x"].shape[0])
    assert adj.sum().item() == 22 and torch.equal(adj, adj.transpose(-1, -2))
    assert mol_tensors("not a smiles") is None


def test_mass_match_channels():
    model = PeakAtomModel(MCFG, PCFG)
    mass = torch.tensor([[100.0, 150.0]], dtype=torch.float64)
    mz = torch.tensor([[100.0 + M_PROTON, 150.0 + M_PROTON - 2 * M_H, 123.0]])
    pol = torch.zeros(1, 3)
    phi = model.phi(
        mz, pol, mass, torch.ones(1, 3, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    )
    k0 = 3  # H_SHIFTS = -3..3
    assert phi[0, 0, 0, k0] > 0.99 and phi[0, 0, 1].max() < 1e-6
    assert phi[0, 1, 1, k0 - 2] > 0.99  # [f + H - 2H]+
    assert phi[0, 2].max() < 1e-6
    neg = model.phi(
        torch.tensor([[100.0 - M_PROTON]]),
        torch.ones(1, 1),
        mass[:, :1],
        torch.ones(1, 1, dtype=torch.bool),
        torch.ones(1, 1, dtype=torch.bool),
    )
    assert neg[0, 0, 0, k0] > 0.99


def test_zero_init_cross_score_and_gradients():
    torch.manual_seed(0)
    assert PeakAtomConfig().standalone  # default: the peak-fragment score ranks on its own
    model = PeakAtomModel(
        MCFG, PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4, standalone=False)
    )
    mols = [mol_tensors("CCOC(=O)c1ccccc1"), mol_tensors("OCC1OC(O)C(O)C1O"), None]
    mb = _torch(collate_mols(mols))
    m, p, d = 3, 5, MCFG.d_model
    args = (
        torch.randn(m, p, d),
        torch.ones(m, p, dtype=torch.bool),
        torch.randn(m, d),
        torch.tensor([[105.03, 77.04, 151.075, 60.0, 50.0]] * m),
        torch.zeros(m, p),
        torch.rand(m, p),
        mb,
    )
    s = model.cross_score(*args)
    assert torch.all(s == 0)  # zero-initialised head: starts as the two-tower model
    torch.nn.init.normal_(model.head[2].weight, std=0.1)
    s = model.cross_score(*args)
    assert s[2] == 0 and s[0] != 0  # invalid molecule scores 0
    s.sum().backward()
    assert model.gnn[0].mlp[0].weight.grad.abs().sum() > 0
    assert model.cross[0].bias.weight.grad.abs().sum() > 0


def test_sinkhorn_caps_fragment_columns():
    from casmi.models.peakatom import CrossLayer

    layer = CrossLayer(16, 2, 0.0, sinkhorn_iters=20, cap=1.0)
    # 4 peaks all strongly prefer fragment 1 (column 1); fragment 2 is a weaker option
    logits = torch.full((1, 2, 4, 4), -2.0)
    logits[..., 0] = 0.0  # unexplained
    logits[..., 1] = 6.0
    logits[..., 2] = 3.0
    pmask = torch.tensor([[True, True, True, True]])
    plain = logits.softmax(-1)
    a = layer.assign(logits, pmask)
    assert torch.allclose(a.sum(-1), torch.ones(1, 2, 4), atol=1e-5)  # rows still sum to 1
    assert plain[..., 1].sum(-1).min() > 3.5  # softmax: all 4 peaks claim fragment 1
    assert a[..., 1].sum(-1).max() < 1.05  # Sinkhorn: fragment 1 holds ~1 unit
    assert a[..., 2].sum(-1).min() > 0.5  # the rest moves to other options


def test_reverse_and_sinkhorn_variants_run():
    torch.manual_seed(0)
    for kw in ({"sinkhorn_iters": 3}, {"reverse": True}):
        model = PeakAtomModel(MCFG, PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4, **kw))
        mb = _torch(
            collate_mols([mol_tensors("CCOC(=O)c1ccccc1"), mol_tensors("OCC1OC(O)C(O)C1O")])
        )
        s = model.cross_score(
            torch.randn(2, 5, MCFG.d_model),
            torch.tensor([[True] * 4 + [False]] * 2),
            torch.randn(2, MCFG.d_model),
            torch.tensor([[105.03, 77.04, 151.075, 60.0, 0.0]] * 2),
            torch.zeros(2, 5),
            torch.rand(2, 5),
            mb,
        )
        s.sum().backward()
        assert torch.isfinite(s).all() and s.shape == (2,)


def test_learned_capacity_starts_loose_and_gets_gradients():
    from casmi.models.peakatom import CrossLayer

    torch.manual_seed(0)
    layer = CrossLayer(16, 2, 0.0, sinkhorn_iters=3, cap=2.0, learn_cap=True, cap_init=4.0)
    f = torch.randn(1, 3, 16)
    lc = layer.capacity(layer.nk(f))
    assert lc.shape == (1, 2, 1, 4)
    assert torch.allclose(lc[..., 1:].exp(), torch.full((1, 2, 1, 3), 4.0), atol=1e-4)
    p = torch.randn(1, 5, 16)
    phi = torch.rand(1, 5, 3, 7)
    out = layer(p, f, torch.ones(1, 3, dtype=torch.bool), phi, torch.ones(1, 5, dtype=torch.bool))
    out.sum().backward()
    assert layer.cap_head.bias.grad.abs().sum() > 0  # smooth cap: gradient even when loose


def _d2_batch(smiles_list):
    from pathlib import Path

    import pytest

    from casmi.bondtable import BarrierTable
    from casmi.models.peakatom import edge_params

    if not Path("artifacts/cleave/bond_barriers.parquet").exists():
        pytest.skip("bond barriers not built")
    bar = BarrierTable("artifacts/cleave/bond_barriers")
    mols = []
    for s in smiles_list:
        m = mol_tensors(s)
        mols.append({**m, **edge_params(s, m["edges"], bar)})
    return _torch(collate_mols(mols))


def test_d2_starts_as_physics_and_learns_corrections():
    torch.manual_seed(0)
    model = PeakAtomModel(MCFG, PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4, d2=True))
    # ethyl benzoate: benzoyl / phenyl ions present; decoy: methyl phenylacetate (same formula)
    mb = _d2_batch(["CCOC(=O)c1ccccc1", "COC(=O)Cc1ccccc1"])
    m, p, d = 2, 3, MCFG.d_model
    mz = torch.tensor([[105.0335, 77.0386, 123.0441]] * m)
    args = (
        torch.randn(m, p, d),
        torch.ones(m, p, dtype=torch.bool),
        torch.randn(m, d),
        mz,
        torch.zeros(m, p),
        torch.tensor([[1.0, 0.6, 0.3]] * m),
        mb,
    )
    ce = torch.full((m, p), 0.3)  # 30 eV
    s = model.cross_score(*args, peak_ce=ce)
    assert torch.isfinite(s).all() and s[0] > s[1]  # the true structure explains the peaks
    # g = 0 at init: the score is independent of the network (pure physics)
    with torch.no_grad():
        for prm in model.gnn.parameters():
            prm.add_(torch.randn_like(prm))
    s2 = model.cross_score(*args, peak_ce=ce)
    assert torch.allclose(s2, s, atol=1e-5)
    s2.sum().backward()
    assert model.g_head[1].weight.grad.abs().sum() > 0
    assert model.d2_log_scale.grad is not None
    # the cosine is bounded even when the corrections switch every fragment off
    assert (model.last_cos <= 1 + 1e-5).all()
    with torch.no_grad():
        model.g_head[1].bias.fill_(-40.0)
    model.cross_score(*args, peak_ce=ce)
    assert (model.last_cos <= 1 + 1e-5).all() and (model.last_cos >= 0).all()


def test_d2_cosine_bounded_with_duplicate_peaks():
    """Worst case: every fragment ion matched by two peaks, heights = sqrt(prediction)."""
    torch.manual_seed(0)
    model = PeakAtomModel(MCFG, PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4, d2=True))
    mb = _d2_batch(["CCOC(=O)c1ccccc1"])
    ok = mb["fmask"][0] & (mb["depth"][0] > 0)
    ions = sorted(
        {round(float(m) + M_PROTON, 5) for m, o in zip(mb["mass"][0], ok, strict=True) if o}
    )
    ions = [x for x in ions if x >= 50]
    hs = [-1, 0, 1]  # H shifts around each ion
    mz = torch.tensor([[x + k * M_H + d for x in ions for k in hs for d in (0.0, 1e-4)]])
    p = mz.shape[1]

    def cos(w):
        model.cross_score(
            torch.randn(1, p, MCFG.d_model),
            torch.ones(1, p, dtype=torch.bool),
            torch.randn(1, MCFG.d_model),
            mz,
            torch.zeros(1, p),
            w,
            mb,
            peak_ce=torch.full((1, p), 0.3),
        )
        return model.last_cos

    cos(torch.ones(1, p))
    best = cos(model.last_pred.detach().clamp(min=0).sqrt())
    assert (best <= 1 + 1e-5).all() and best > 0.5


def test_frag_select_keeps_most_probable_fragments():
    from rdkit import Chem

    from casmi.fragment import FragmentConfig, enumerate_fragments
    from casmi.models.peakatom import barrier_table, select_fragments

    bar_path = "artifacts/cleave/bond_barriers"
    if not Path(bar_path + ".parquet").exists():
        pytest.skip("no bond barrier table")
    # a glycosylated flavonoid (~60 heavy atoms): more single-cleavage fragments than the cap
    smi = (
        "OC1C(O)C(OC2=CC(O)=C3C(=O)C=C(OC3=C2)c2ccc(O)c(O)c2)OC(COC2OC(CO)C(O)C(O)C2O)"
        "C1OC1OC(C)C(O)C(O)C1O"
    )
    m = Chem.MolFromSmiles(smi)
    fr = enumerate_fragments(m, FragmentConfig(max_depth=1))
    assert len(fr.masses) > 32
    idx = select_fragments(m, fr, barrier_table(bar_path), 32)
    assert len(idx) == 32 and idx[0] == 0 and len(set(idx.tolist())) == 32
    assert (np.asarray(fr.masses)[idx[1:]] + M_PROTON >= 50).all()
    t = mol_tensors(smi, 32, bar_path)
    assert t["mem"].shape[0] == 32 and t["mem"][0].all()  # intact molecule first
    assert not np.array_equal(t["mass"], mol_tensors(smi, 32)["mass"])  # differs from enum order


def test_collate_all_none_keeps_d2_fields():
    mb = collate_mols([None, None], d2=True)
    assert {"bE", "bs", "bring", "nall"} <= set(mb) and not mb["valid"].any()


def test_frag_logw_feature_sorted_and_used(tmp_path):
    bar_path = "artifacts/cleave/bond_barriers"
    if not Path(bar_path + ".parquet").exists():
        pytest.skip("no bond barrier table")
    smi = "OC1C(O)C(OC2=CC(O)=C3C(=O)C=C(OC3=C2)c2ccc(O)c(O)c2)OC(CO)C1O"
    t = mol_tensors(smi, 16, bar_path)
    lw = t["logw"]
    assert lw[0] == 0 and (lw[1:] <= 0).all() and (np.diff(lw[1:]) <= 1e-6).all()
    assert "logw" not in mol_tensors(smi, 16)
    mb = collate_mols([t, None])
    assert mb["logw"].shape == mb["mass"].shape and (mb["logw"][1] == 0).all()
    # molstore round trip keeps logw
    import pyarrow as pa
    import pyarrow.parquet as pq

    from casmi.models.molstore import MolStore, build

    db = tmp_path / "db.parquet"
    pq.write_table(pa.table({"smiles": [smi, "CCO"]}), db)
    build(str(db), str(tmp_path / "ms"), workers=1, max_frags=16, select=bar_path)
    got = MolStore(str(tmp_path / "ms"), select=bar_path).get(0)
    np.testing.assert_allclose(got["logw"], lw)
    # zero-initialised: the feature starts as a no-op, and gradients reach it
    cfg = PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4, frag_logw=True, frag_select=True)
    model = PeakAtomModel(MCFG, cfg).eval()
    tb = _torch(mb)
    f = model.fragments(tb)
    model.cfg = PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4)
    torch.testing.assert_close(f, model.fragments(tb))  # zero init: no-op at start
    model.cfg = cfg
    model.fragments(tb).sum().backward()
    assert model.flogw.weight.grad.abs().sum() > 0


def test_cut_pools_masks_zero_init_and_gradients():
    smi = "CCOC(=O)c1ccccc1"  # ethyl benzoate; atoms 0 C, 1 C, 2 O, 3 C(=O), 4 O, 5-10 ring
    t = mol_tensors(smi)
    mb = _torch(collate_mols([t, None]))
    adj = dense_adj(mb["edges"], mb["x"].shape[1])
    cut_in, cut_out, rest = PeakAtomModel.cut_masks(mb["mem"].float(), adj, mb["amask"])
    assert cut_in[0, 0].sum() == 0 and cut_out[0, 0].sum() == 0 and rest[0, 0].sum() == 0  # intact
    benzoyl = [i for i in range(len(t["mass"])) if abs(t["mass"][i] - 105.034) < 1e-3][0]
    assert cut_in[0, benzoyl].nonzero().ravel().tolist() == [3]  # carbonyl C at the cut
    assert cut_out[0, benzoyl].nonzero().ravel().tolist() == [2]  # ester O across the cut
    assert rest[0, benzoyl].nonzero().ravel().tolist() == [0, 1, 2]  # ethoxy = neutral loss
    assert (cut_in[1] == 0).all() and (rest[1] == 0).all()  # padded molecule
    cfg = PeakAtomConfig(gnn_layers=1, cross_layers=1, n_heads=4, cut_pools=True)
    model = PeakAtomModel(MCFG, cfg).eval()
    f = model.fragments(mb)
    model.cfg = PCFG
    torch.testing.assert_close(f, model.fragments(mb))  # zero init: no-op at start
    model.cfg = cfg
    model.fragments(mb).sum().backward()
    assert model.fcut.weight.grad.abs().sum() > 0

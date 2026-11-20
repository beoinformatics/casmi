import numpy as np
import torch

from casmi.models.merged import MergedConfig, MergedModel, merge

CFG = MergedConfig(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    mol_hidden=64,
    d_emb=16,
    fp_bits=64,
    max_peaks=8,
    per_spectrum_peaks=8,
)


def test_merge_matches_ions_and_reads_energy_trend():
    # ion A 150.0500 grows with energy, ion B 200.1000 fades; 2nd spectrum shifted by +2 ppm
    s1 = (np.array([150.0500, 200.1000]), np.array([0.2, 1.0]))
    s2 = (np.array([150.0503, 200.1004]), np.array([0.6, 0.5]))
    s3 = (np.array([150.0501, 200.1001]), np.array([1.0, 0.1]))
    tok, mask, ptok = merge([s1, s2, s3], [10, 20, 40], [0, 0, 0], [300.0] * 3, CFG)
    assert mask.sum() == 2  # two ions, not six peaks
    a, b = tok[0], tok[1]  # m/z-sorted
    assert abs(a[0] - 150.05) < 1e-3 and a[3] == 1.0  # present in all spectra
    assert a[7] > 0.9 and b[7] < -0.9  # slope: A grows, B fades
    assert abs(a[5] - 0.40) < 1e-6 and abs(b[5] - 0.10) < 1e-6  # energy of max intensity
    assert a[6] == 1.0 and 0 < a[4] < 0.5  # energies known; spread of ~1 ppm (/10)
    assert np.all(ptok[:2] == 300.0)


def test_polarities_do_not_merge():
    s = (np.array([150.05]), np.array([1.0]))
    tok, mask, _ = merge([s, s], [20, 20], [0, 1], [300.0, 298.0], CFG)
    assert mask.sum() == 2 and set(tok[:2, 8]) == {0.0, 1.0}


def test_spec_interface_returns_one_row():
    m = MergedModel(CFG).eval()
    s, p = 3, 8
    peaks = torch.rand(s, p, 2) * torch.tensor([400.0, 1.0])
    peaks[..., 0] = peaks[..., 0].sort(-1).values
    with torch.no_grad():
        row = m.spec(
            peaks,
            torch.ones(s, p, dtype=torch.bool),
            torch.zeros(s, dtype=torch.long),
            torch.zeros(s, dtype=torch.long),
            torch.zeros(s, dtype=torch.long),
            torch.tensor([10.0, 20.0, 40.0]),
            torch.full((s,), 450.0),
        )
    assert row.shape == (1, 16) and torch.isfinite(row).all()


def test_z_head_score_modes():
    from dataclasses import replace

    m = MergedModel(replace(CFG, z_head=True)).eval()
    s, p = 2, 8
    peaks = torch.rand(s, p, 2) * torch.tensor([400.0, 1.0])
    peaks[..., 0] = peaks[..., 0].sort(-1).values
    args = (
        peaks,
        torch.ones(s, p, dtype=torch.bool),
        torch.zeros(s, dtype=torch.long),
        torch.zeros(s, dtype=torch.long),
        torch.zeros(s, dtype=torch.long),
        torch.tensor([10.0, 40.0]),
        torch.full((s,), 450.0),
    )
    bits = (torch.rand(5, 64) > 0.5).float()
    with torch.no_grad():
        for mode, d in (("emb", 16), ("fz", 64), ("sum", 80)):
            m.score_mode = mode
            row, cols = m.spec(*args), m.score_cols(bits)
            assert row.shape == (1, d) and cols.shape == (5, d)
        m.score_mode = "sum"
        m.score_mode = "emb"
        e = m.spec(*args) @ m.score_cols(bits).T
        m.score_mode = "fz"
        f = m.spec(*args) @ m.score_cols(bits).T
        m.score_mode = "sum"
        both = m.spec(*args) @ m.score_cols(bits).T
    assert torch.allclose(both, e + f / 100.0, atol=1e-5)
    # a checkpoint without the head still loads into a model without it
    MergedModel(CFG).load_state_dict(MergedModel(CFG).state_dict())


def _random_spectra(rng, n_spec=4, n_peaks=30):
    base = np.sort(rng.uniform(50, 400, n_peaks))
    out = []
    for _ in range(n_spec):
        keep = rng.random(n_peaks) < 0.7
        mz = base[keep] * (1 + rng.normal(0, 2e-6, keep.sum()))
        it = rng.random(keep.sum())
        out.append((mz, it / it.max()))
    return out


def test_merge_sources_point_at_their_peaks():
    rng = np.random.default_rng(1)
    cfg = MergedConfig(max_peaks=24, per_spectrum_peaks=16, dreams_m=3)
    sp = _random_spectra(rng)
    tok, mask, ptok = merge(sp, [10, 20, 30, 40], [0] * 4, [450.0] * 4, cfg)
    t2, m2, p2, ds, src, srcw = merge(sp, [10, 20, 30, 40], [0] * 4, [450.0] * 4, cfg, True)
    assert np.array_equal(tok, t2) and np.array_equal(mask, m2) and np.array_equal(ptok, p2)
    assert ds.shape == (4, 17, 2) and np.all(ds[:, 0, 0] == 450.0)
    flat = ds.reshape(-1, 2)
    for i in np.flatnonzero(mask):
        f = src[i][src[i] >= 0]
        assert len(f) >= 1 and abs(srcw[i].sum() - 1) < 1e-5
        assert np.all(np.abs(flat[f, 0] - tok[i, 0]) < 0.01)  # sources are this ion's peaks
        assert np.all(f % 17 != 0)  # never a precursor token


def test_hybrid_with_zero_projection_equals_merged():
    from casmi.models.dreams import DreamsBackbone

    torch.manual_seed(0)
    cfg = MergedConfig(**{**CFG.to_dict(), "max_peaks": 24, "per_spectrum_peaks": 16})
    hyb_cfg = MergedConfig(**{**cfg.to_dict(), "dreams": True, "dreams_m": 3})
    plain, hyb = MergedModel(cfg).eval(), MergedModel(hyb_cfg).eval()
    missing, _ = hyb.load_state_dict(plain.state_dict(), strict=False)
    assert all(k.startswith(("enc.dproj.", "enc.dcls.")) for k in missing)
    bb = DreamsBackbone()
    for q in bb.parameters():
        torch.nn.init.normal_(q, std=0.02)
    hyb.attach_backbone(bb)
    sp = _random_spectra(np.random.default_rng(2))
    peaks = torch.zeros(4, 30, 2)
    mask = torch.zeros(4, 30, dtype=torch.bool)
    for i, (mz, it) in enumerate(sp):
        peaks[i, : len(mz), 0], peaks[i, : len(mz), 1] = torch.tensor(mz), torch.tensor(it)
        mask[i, : len(mz)] = True
    args = (
        peaks,
        mask,
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.tensor([10.0, 20, 30, 40]),
        torch.full((4,), 450.0),
    )
    with torch.no_grad():
        a, b = plain.spec(*args), hyb.spec(*args)
        assert torch.allclose(a, b, atol=1e-6)
        torch.nn.init.normal_(hyb.enc.dproj[1].weight, std=0.1)  # DreaMS now changes the output
        assert not torch.allclose(a, hyb.spec(*args), atol=1e-3)

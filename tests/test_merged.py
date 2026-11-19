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

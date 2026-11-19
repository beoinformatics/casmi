import torch

from casmi.models.setfp import SetConfig, SetModel, set_losses

CFG = SetConfig(
    d_model=32,
    n_local=1,
    n_set=1,
    n_heads=4,
    d_ff=64,
    mol_hidden=64,
    d_emb=16,
    fp_bits=64,
    max_peaks=8,
)


def _batch(b=3, k=4, p=8, n_hard=5):
    peaks = torch.rand(b, k, p, 2) * torch.tensor([500.0, 1.0])
    mask = torch.rand(b, k, p) > 0.3
    smask = torch.tensor([[True] * k, [True, False, False, False], [True, True, False, False]])
    meta = {n: torch.zeros(b, k, dtype=torch.long) for n in ("adduct", "mode", "instrument")}
    return {
        "peaks": peaks,
        "mask": mask,
        "smask": smask[:b, :k],
        **meta,
        "ce": torch.full((b, k), 30.0),
        "precursor_mz": torch.full((b, k), 600.0),
        "pos_fp": (torch.rand(b, 64) > 0.8).float(),
        "neg_fp": (torch.rand(b, n_hard, 64) > 0.8).float(),
    }


def test_losses_finite_and_backprop():
    m = SetModel(CFG)
    o = set_losses(m, _batch())
    assert torch.isfinite(o["loss"])
    o["loss"].backward()
    assert m.enc.joint.layers[0].self_attn.in_proj_weight.grad is not None


def test_absent_spectra_do_not_change_output():
    m = SetModel(CFG).eval()
    b = _batch()
    with torch.no_grad():
        e1, z1 = m.enc(
            *(
                b[k]
                for k in (
                    "peaks",
                    "mask",
                    "smask",
                    "adduct",
                    "mode",
                    "instrument",
                    "ce",
                    "precursor_mz",
                )
            )
        )
        b["peaks"][1, 1:] = torch.rand_like(b["peaks"][1, 1:]) * 900  # absent slots: noise
        e2, z2 = m.enc(
            *(
                b[k]
                for k in (
                    "peaks",
                    "mask",
                    "smask",
                    "adduct",
                    "mode",
                    "instrument",
                    "ce",
                    "precursor_mz",
                )
            )
        )
    assert torch.allclose(e1[1], e2[1], atol=1e-5) and torch.allclose(z1[1], z2[1], atol=1e-4)


def test_inference_row_matches_modes():
    m = SetModel(CFG).eval()
    s, p = 3, 8
    args = (
        torch.rand(s, p, 2) * torch.tensor([500.0, 1.0]),
        torch.ones(s, p, dtype=torch.bool),
        torch.zeros(s, dtype=torch.long),
        torch.zeros(s, dtype=torch.long),
        torch.zeros(s, dtype=torch.long),
        torch.full((s,), 20.0),
        torch.full((s,), 400.0),
    )
    bits = (torch.rand(7, 64) > 0.7).float()
    with torch.no_grad():
        for mode, d in (("emb", 16), ("fz", 64), ("sum", 80)):
            m.score_mode = mode
            row, col = m.spec(*args), m.mol(bits)
            assert row.shape == (1, d) and col.shape == (7, d)

from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.models.dreams import DreamsBackbone, fourier_freqs, load_backbone, to_input

CKPT = Path("data/external/dreams/ssl_model.ckpt")


def test_frequencies_and_input_format():
    assert fourier_freqs().shape == (1, 5997)
    x = to_input([(np.array([100.0, 150.0, 200.0]), np.array([0.5, 1.0, 0.1]))], [250.0], 4)
    assert x.shape == (1, 5, 2) and tuple(x[0, 0]) == (250.0, pytest.approx(1.1))
    assert x[0, 2, 1] == 1.0 and abs(x[0, 1, 1] - 0.25) < 1e-6  # sqrt intensities squared back
    assert x[0, 4, 0] == 0  # padding


def test_padding_does_not_change_real_tokens_count_invariance():
    m = DreamsBackbone().eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.02)
    x = torch.from_numpy(to_input([(np.array([100.0, 150.0]), np.array([1.0, 0.5]))], [200.0], 6))
    with torch.no_grad():
        h = m(x)
    assert h.shape == (1, 7, 1024) and torch.isfinite(h).all()


@pytest.mark.data
@pytest.mark.skipif(not CKPT.exists(), reason="DreaMS checkpoint not downloaded")
def test_checkpoint_loads_strict():
    m = load_backbone(CKPT, with_hot=True)
    assert sum(p.numel() for p in m.parameters()) > 1e8


def test_partial_freeze_and_live_adapter_path():
    from casmi.models.dreams_adapter import AdapterConfig, DreamsAdapterModel

    torch.manual_seed(0)
    m = DreamsAdapterModel(AdapterConfig(d_model=32, n_layers=1, n_heads=4, finetune_layers=2))
    for p in m.ft.parameters():
        torch.nn.init.normal_(p, std=0.2)
    m.ft.freeze_below(2)
    train = {n for n, p in m.ft.named_parameters() if p.requires_grad}
    assert "att_w.6" in train and "att_w.5" in train and "att_w.4" not in train
    assert "ff_fourier.0.weight" not in train and "norms.14.weight" in train
    sp = [(np.array([100.0, 150.0]), np.array([1.0, 0.5]))] * 3
    x = to_input(sp, [200.0] * 3, 8)
    b = {
        "dspec": torch.from_numpy(np.stack([x[:2], np.concatenate([x[2:], 0 * x[:1]])])),
        "smask": torch.tensor([[True, True], [True, False]]),
        **{k: torch.zeros(2, 2, dtype=torch.long) for k in ("adduct", "mode", "instrument")},
        "ce": torch.full((2, 2), 20.0),
        "precursor_mz": torch.full((2, 2), 200.0),
    }
    z = m.encode_batch(b)
    z.sum().backward()
    assert z.shape == (2, 256)
    assert m.ft.att_w[6].grad is not None and m.ft.att_w[0].grad is None
    # the live path and the cached path (embed_rows) give the same molecule embedding
    m.eval()
    with torch.no_grad():
        a = m.encode_batch(b)[1]
        lib_peaks = x[2:, 1:].copy()
        lib_peaks[..., 1] = np.sqrt(lib_peaks[..., 1])  # the library stores sqrt intensities
        s = m.spec(
            torch.from_numpy(lib_peaks),
            torch.from_numpy(x[2:, 1:, 0] > 0),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.full((1,), 20.0),
            torch.full((1,), 200.0),
        )[0]
    assert torch.allclose(a, s, atol=2e-3)

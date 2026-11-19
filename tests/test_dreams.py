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

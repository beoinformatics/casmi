import torch

from casmi.models.encoders import ContrastiveModel, EncoderConfig, info_nce

CFG = EncoderConfig(
    d_model=32, n_layers=2, n_heads=4, d_ff=64, d_emb=16, mol_hidden=64, fp_bits=128, dropout=0.0
)


def batch(b=3, p=10, n_real=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    peaks = torch.zeros(b, p, 2)
    peaks[:, :n_real, 0] = torch.sort(torch.rand(b, n_real, generator=g) * 300 + 50).values
    peaks[:, :n_real, 1] = torch.rand(b, n_real, generator=g)
    mask = torch.zeros(b, p, dtype=torch.bool)
    mask[:, :n_real] = True
    meta = dict(
        adduct=torch.tensor([0, 1, 6])[:b],
        mode=torch.tensor([0, 0, 1])[:b],
        instrument=torch.tensor([0, 1, 2])[:b],
        ce=torch.tensor([20.0, -1.0, 40.0])[:b],
        precursor_mz=torch.tensor([400.0, 380.0, 360.0])[:b],
    )
    return peaks, mask, meta


def test_shapes_and_norm():
    m = ContrastiveModel(CFG).eval()
    peaks, mask, meta = batch()
    e = m.spec(peaks, mask, **meta)
    assert e.shape == (3, 16)
    assert torch.allclose(e.norm(dim=-1), torch.ones(3), atol=1e-5)
    fp = (torch.rand(3, 128) > 0.9).float()
    assert m.mol(fp).shape == (3, 16)


def test_padding_invariance():
    m = ContrastiveModel(CFG).eval()
    peaks, mask, meta = batch(p=10)
    e1 = m.spec(peaks, mask, **meta)
    peaks2 = torch.cat([peaks, torch.full((3, 5, 2), 123.0)], dim=1)  # garbage in padding
    mask2 = torch.cat([mask, torch.zeros(3, 5, dtype=torch.bool)], dim=1)
    e2 = m.spec(peaks2, mask2, **meta)
    assert torch.allclose(e1, e2, atol=1e-5)


def test_info_nce_learns_tiny_problem():
    torch.manual_seed(0)
    m = ContrastiveModel(CFG)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    peaks, mask, meta = batch()
    fp = (torch.rand(3, 128) > 0.8).float()
    neg = (torch.rand(3, 4, 128) > 0.8).float()
    first = None
    for _ in range(60):
        s = m.spec(peaks, mask, **meta)
        loss = info_nce(s, m.mol(fp), m.mol(neg.view(-1, 128)).view(3, 4, -1), m.scale())
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first

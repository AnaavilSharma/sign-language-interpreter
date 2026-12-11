import pytest
import torch

from models.model import EncoderConfig, HeadConfig, ModelConfig, SignModel


def model(n=7):
    cfg = ModelConfig(
        EncoderConfig(in_dim=20, max_len=16, d_model=32, n_layers=2, n_heads=4),
        [HeadConfig("isl_isolated", "classification", n)],
    )
    return SignModel(cfg).eval()


def test_output_shape():
    m = model()
    out = m(torch.randn(3, 16, 20), torch.ones(3, 16, dtype=torch.bool), "isl_isolated")
    assert out.shape == (3, 7)


def test_padding_does_not_change_output():
    m = model()
    x = torch.randn(1, 16, 20)
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[:, :10] = True
    a = m(x, mask, "isl_isolated")
    x2 = x.clone()
    x2[:, 10:] = torch.randn(1, 6, 20) * 100
    assert torch.allclose(a, m(x2, mask, "isl_isolated"), atol=1e-5)


def test_heads_registered_by_config():
    m = model()
    m.add_head(HeadConfig("asl_isolated", "classification", 250))
    out = m(torch.randn(1, 16, 20), torch.ones(1, 16, dtype=torch.bool), "asl_isolated")
    assert out.shape == (1, 250)
    with pytest.raises(KeyError):
        m(torch.randn(1, 16, 20), torch.ones(1, 16, dtype=torch.bool), "bsl_isolated")
    with pytest.raises(ValueError):
        m.add_head(HeadConfig("x", "nonsense", 3))

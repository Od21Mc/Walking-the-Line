import numpy as np
import torch

from walking_the_line.graph import build_rw_in_mask
from walking_the_line.models import CausalBackbone, BinaryBackboneModel


def sample_model():
    rng = np.random.RandomState(404)
    presence = (rng.rand(8, 7, 17) < 0.6).astype(np.float32)
    presence[:, :, 2] = 0
    mask = build_rw_in_mask(presence, seed=7)
    torch.manual_seed(123)
    model = BinaryBackboneModel(CausalBackbone(mask, max_len=7, n_heads=3, d_ff=64, dropout=0.0))
    return model, mask


def test_reference_forward_on_synthetic_values():
    model, mask = sample_model()
    assert mask.shape == (51, 68)
    x = torch.linspace(-1.0, 1.0, 2 * 7 * 68).view(2, 7, 68)
    positions = torch.arange(1, 8).expand(2, -1)
    model.eval()
    with torch.no_grad():
        output = model(x, positions)
    assert output.shape == (2, 7)
    assert torch.isfinite(output).all()


def test_masked_weights_have_zero_gradient_outside_support():
    model, _ = sample_model()
    inputs = torch.randn(2, 7, 68)
    positions = torch.arange(1, 8).expand(2, -1)
    model(inputs, positions).sum().backward()
    masked = model.backbone.enc.rw
    assert torch.all(masked.weight.grad[masked.mask == 0] == 0)


def test_future_observation_cannot_change_past_output():
    model, _ = sample_model()
    model.eval()
    inputs = torch.randn(2, 7, 68)
    positions = torch.arange(1, 8).expand(2, -1)
    changed = inputs.clone()
    changed[:, 5:, :] += torch.randn_like(changed[:, 5:, :]) * 8
    with torch.no_grad():
        original = model(inputs, positions)
        altered = model(changed, positions)
    torch.testing.assert_close(original[:, :5], altered[:, :5], rtol=0, atol=1e-6)


def test_padding_cannot_affect_prefix_predictions():
    model, _ = sample_model()
    model.eval()
    inputs = torch.randn(2, 7, 68)
    positions = torch.arange(1, 8).expand(2, -1)
    pad_mask = torch.tensor([[False] * 5 + [True] * 2, [False] * 6 + [True]])
    altered = inputs.clone()
    altered[pad_mask] = 1000.0
    with torch.no_grad():
        expected = model(inputs, positions, pad_mask=pad_mask)
        actual = model(altered, positions, pad_mask=pad_mask)
    torch.testing.assert_close(expected[~pad_mask], actual[~pad_mask], rtol=0, atol=1e-6)

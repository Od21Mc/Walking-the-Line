"""Numerical regression fixtures generated solely from synthetic observations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from walking_the_line.graph import build_rw_in_mask
from walking_the_line.models import BinaryBackboneModel, CausalBackbone


REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "synthetic_reference.json").read_text())


def _presence():
    rng = np.random.RandomState(404)
    presence = (rng.random_sample((8, 7, 17)) < 0.6).astype(np.float32)
    presence[:, :, 2] = 0
    return presence


def _model():
    mask = build_rw_in_mask(_presence(), seed=7)
    torch.manual_seed(123)
    return BinaryBackboneModel(CausalBackbone(mask, max_len=7, n_heads=3, d_ff=64, dropout=0.0))


def test_full_support_bytes_match_reference():
    for seed in (7, 42):
        mask = build_rw_in_mask(_presence(), seed=seed)
        actual = hashlib.sha256(mask.numpy().tobytes()).hexdigest()
        assert actual == REFERENCE[f"mask_seed{seed}_sha256"]
    assert int(build_rw_in_mask(_presence(), seed=7).sum()) == REFERENCE["mask_seed7_ones"]


def test_initialized_logits_match_reference():
    model = _model().eval()
    x = torch.linspace(-1.0, 1.0, 2 * 7 * 68).view(2, 7, 68)
    positions = torch.arange(1, 8).expand(2, -1)
    with torch.no_grad():
        actual = model(x, positions)
    torch.testing.assert_close(actual, torch.tensor(REFERENCE["logits_before"]), rtol=0, atol=3e-6)


def test_one_optimizer_step_and_masked_gradients_match_reference():
    model = _model()
    model.train()
    x = torch.linspace(-1.0, 1.0, 2 * 7 * 68).view(2, 7, 68)
    positions = torch.arange(1, 8).expand(2, -1)
    y = torch.tensor([[0, 1, 0, 1, 1, 0, 0], [1, 0, 0, 1, 0, 0, 1]], dtype=torch.float32)
    valid = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    positives = float((y * valid).sum())
    positive_weight = torch.tensor([(valid.sum().item() - positives) / positives])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x, positions, pad_mask=valid < 0.5)
    raw = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=positive_weight)
    ((raw * valid).sum() / valid.sum()).backward()
    masked_layer = model.backbone.enc.rw
    assert int(torch.count_nonzero(masked_layer.weight.grad[masked_layer.mask == 0])) == REFERENCE["gradient_outside_support_nonzero"]
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        updated = model(x, positions, pad_mask=valid < 0.5)
    torch.testing.assert_close(updated, torch.tensor(REFERENCE["logits_after_update"]), rtol=0, atol=5e-6)

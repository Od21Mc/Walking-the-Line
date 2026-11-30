"""Dataset-neutral fitting and inference for the binary RW-in Transformer.

This module intentionally leaves sequence construction, split allocation and
label semantics to the caller. The stopping partition must be disjoint from
fitting at the subject level; this cannot be inferred from anonymous arrays.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import SequenceBatch, robust_stats, four_channel_input
from .graph import build_rw_in_mask
from .models import BinaryBackboneModel, CausalBackbone


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for fitting a binary predictor on padded sequences.

    The defaults follow the public RW-in binary training schedule. Model
    width is determined by the number of sampled walks, not by ``d_ff``.
    A missing ``n_heads`` chooses the largest divisor from 8 through 1.
    """

    epochs: int = 80
    patience: int = 12
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-3
    grad_clip: float = 2.0
    min_ap_improvement: float = 1e-4
    dropout: float = 0.10
    n_heads: int | None = None
    d_ff: int | None = None
    threshold: float = 0.50
    walks_per_node: int = 3
    walk_length: int = 5
    max_walks: int = 2046

    def validate(self) -> None:
        if min(self.epochs, self.patience, self.batch_size, self.walks_per_node, self.walk_length, self.max_walks) < 1:
            raise ValueError("Epochs, patience, batch size and walk sizes must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip <= 0 or self.min_ap_improvement < 0:
            raise ValueError("Invalid optimizer or checkpoint-selection settings")
        if not 0 <= self.dropout < 1 or not 0 < self.threshold <= 1:
            raise ValueError("Dropout and similarity threshold are out of range")
        if self.n_heads is not None and self.n_heads < 1:
            raise ValueError("n_heads must be positive")
        if self.d_ff is not None and self.d_ff < 1:
            raise ValueError("d_ff must be positive")


@dataclass
class TrainingResult:
    """Fitted binary model and fitting-only preprocessing parameters."""

    model: BinaryBackboneModel
    median: np.ndarray
    mad: np.ndarray
    mask: torch.Tensor
    best_epoch: int
    stop_ap: float
    epochs_run: int

    def predict_proba(self, batch: SequenceBatch, *, batch_size: int = 64, device: str = "cpu") -> np.ndarray:
        """Predict all positions; consumers must ignore padded output entries."""
        batch.validate()
        if batch.values.shape[-1] != len(self.median):
            raise ValueError("Prediction input has a different measurement schema")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        x = torch.from_numpy(four_channel_input(batch.values, batch.presence, self.median, self.mad))
        positions = torch.as_tensor(batch.positions, dtype=torch.long)
        valid = torch.as_tensor(batch.valid, dtype=torch.float32)
        model = self.model.to(device).eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                stop = start + batch_size
                logits = model(x[start:stop].to(device), positions[start:stop].to(device), pad_mask=(valid[start:stop] < 0.5).to(device))
                outputs.append(torch.sigmoid(logits).cpu().numpy())
        result = np.concatenate(outputs, axis=0)
        model.cpu()
        return result


def _average_precision(model: BinaryBackboneModel, x: torch.Tensor, y: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor, device: torch.device, batch_size: int) -> float:
    """Compute average precision across valid stopping positions only."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = start + batch_size
            logits = model(x[start:stop].to(device), positions[start:stop].to(device), pad_mask=(valid[start:stop] < 0.5).to(device))
            predictions.append(torch.sigmoid(logits).cpu())
    scores = torch.cat(predictions).numpy()
    eligible = valid.numpy() > 0.5
    return float(average_precision_score(y.numpy()[eligible], scores[eligible]))


def fit_binary_model(fit: SequenceBatch, stop: SequenceBatch, *, seed: int = 7, config: TrainingConfig | None = None, mask: torch.Tensor | None = None, device: str = "cpu") -> TrainingResult:
    """Fit a causal binary predictor with early stopping on separate subjects.

    ``fit`` supplies the co-presence graph, normalization statistics and
    optimization batches. ``stop`` is used only for checkpoint selection.
    Both must be constructed independently by the caller. An optional static
    ``mask`` lets a reviewer compare alternative graph samplers with identical
    optimization and Transformer code; it must be built on fitting data only.

    Optimization uses padding-masked BCEWithLogits with the fitting-set
    negative/positive ratio, AdamW, gradient clipping and AP-based early
    stopping. The returned model holds the best checkpoint on CPU.
    """
    config = config or TrainingConfig()
    config.validate()
    fit.validate()
    stop.validate()
    if fit.values.shape[-1] != stop.values.shape[-1]:
        raise ValueError("Fitting and stopping sets use different measurement schemas")
    if fit.values.shape[1] != stop.values.shape[1]:
        raise ValueError("Provide fitting and stopping sequences padded to the same length")
    if max(np.max(fit.positions[fit.valid == 1]), np.max(stop.positions[stop.valid == 1])) > fit.values.shape[1]:
        raise ValueError("Ordinal positions exceed the length of the padded input")

    y_fit = np.asarray(fit.labels[fit.valid == 1], dtype=int)
    y_stop = np.asarray(stop.labels[stop.valid == 1], dtype=int)
    if len(np.unique(y_fit)) < 2 or len(np.unique(y_stop)) < 2:
        raise ValueError("Both fitting and stopping partitions need positive and negative labels")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    median, mad = robust_stats(fit.values, fit.presence)
    x_fit = torch.from_numpy(four_channel_input(fit.values, fit.presence, median, mad))
    x_stop = torch.from_numpy(four_channel_input(stop.values, stop.presence, median, mad))
    if mask is None:
        mask = build_rw_in_mask(fit.presence, seed=seed, threshold=config.threshold, walks_per_node=config.walks_per_node, walk_length=config.walk_length, max_walks=config.max_walks)
    if tuple(mask.shape)[1:] != (4 * fit.values.shape[-1],) or mask.shape[0] == 0:
        raise ValueError("The mask must have shape (number_of_walks, 4 * measurements)")

    width = int(mask.shape[0])
    heads = config.n_heads or next(n for n in (8, 7, 6, 5, 4, 3, 2, 1) if width % n == 0)
    if width % heads:
        raise ValueError("The walk count must be divisible by n_heads")
    backbone = CausalBackbone(mask, max_len=fit.values.shape[1], n_heads=heads, d_ff=config.d_ff or 4 * width, dropout=config.dropout)
    model = BinaryBackboneModel(backbone).to(device)
    torch_device = torch.device(device)

    y = torch.as_tensor(fit.labels, dtype=torch.float32)
    valid = torch.as_tensor(fit.valid, dtype=torch.float32)
    positions = torch.as_tensor(fit.positions, dtype=torch.long)
    stop_y = torch.as_tensor(stop.labels, dtype=torch.float32)
    stop_valid = torch.as_tensor(stop.valid, dtype=torch.float32)
    stop_positions = torch.as_tensor(stop.positions, dtype=torch.long)
    training_set = TensorDataset(x_fit, y, valid, positions)
    loader = DataLoader(training_set, batch_size=config.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)

    positives = float(y_fit.sum())
    negatives = float(len(y_fit) - positives)
    positive_weight = torch.tensor([negatives / max(positives, 1.0)], dtype=torch.float32, device=torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_ap, best_epoch, best_state, stale, epochs_run = -float("inf"), 0, None, 0, 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        for xb, yb, vb, pb in loader:
            xb, yb, vb, pb = xb.to(torch_device), yb.to(torch_device), vb.to(torch_device), pb.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, pb, pad_mask=vb < 0.5)
            raw = F.binary_cross_entropy_with_logits(logits, yb, reduction="none", pos_weight=positive_weight)
            loss = (raw * vb).sum() / vb.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

        stop_ap = _average_precision(model, x_stop, stop_y, stop_positions, stop_valid, torch_device, config.batch_size)
        epochs_run = epoch
        if stop_ap > best_ap + config.min_ap_improvement:
            best_ap, best_epoch, best_state, stale = stop_ap, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= config.patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    return TrainingResult(model.cpu(), median, mad, mask.detach().clone().cpu(), best_epoch, best_ap, epochs_run)

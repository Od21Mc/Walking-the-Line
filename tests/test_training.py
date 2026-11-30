import numpy as np
import pytest
import torch

from walking_the_line.data import SequenceBatch
from walking_the_line.training import TrainingConfig, fit_binary_model


def sequences(seed, n=14, t=4, d=4):
    rng = np.random.RandomState(seed)
    values = rng.normal(size=(n, t, d)).astype(np.float32)
    presence = (rng.rand(n, t, d) > .25).astype(np.float32)
    values[presence == 0] = np.nan
    valid = np.ones((n, t), np.float32)
    valid[:3, -1] = 0
    presence[valid == 0] = 0
    values[valid == 0] = np.nan
    labels = np.array([[int((i + step) % 2 == 0) for step in range(t)] for i in range(n)], dtype=np.float32)
    positions = np.broadcast_to(np.arange(1, t + 1), (n, t)).copy()
    return SequenceBatch(values, presence, labels, valid, positions)


def test_fits_and_predicts_synthetic_sequences():
    torch.set_num_threads(2)
    fit, stop = sequences(101), sequences(102, n=8)
    config = TrainingConfig(epochs=3, patience=2, batch_size=8, dropout=0.0, d_ff=24)
    result = fit_binary_model(fit, stop, seed=7, config=config)
    assert 1 <= result.best_epoch <= 3
    assert 0 <= result.stop_ap <= 1
    assert result.mask.shape[1] == 4 * fit.values.shape[-1]
    assert result.model.training is False
    probs = result.predict_proba(stop)
    assert probs.shape == stop.labels.shape
    assert np.isfinite(probs).all()
    assert np.all((probs >= 0) & (probs <= 1))


def test_fit_requires_two_classes_and_separate_valid_shapes():
    fit, stop = sequences(101), sequences(102, n=8)
    stop.labels[:] = 0
    with pytest.raises(ValueError, match="positive and negative"):
        fit_binary_model(fit, stop, config=TrainingConfig(epochs=1))
    stop = sequences(102, n=8)
    stop.positions[0, 0] = 20
    with pytest.raises(ValueError, match="Ordinal positions"):
        fit_binary_model(fit, stop, config=TrainingConfig(epochs=1))
